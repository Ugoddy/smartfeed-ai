"""Ranking service: model + online features + live state + request metrics.

The FastAPI app (``api.py``) is a thin layer over this class, so the logic can be tested and
reused (for example by the live-feed simulator in Phase 5) without HTTP.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from smartfeed import __version__
from smartfeed.config import MODELS_DIR, REPORTS_DIR
from smartfeed.features.build import FEATURES, NS_PER_HOUR
from smartfeed.models.explain import explain as explain_rows
from smartfeed.serving.online import OnlineFeatures


@dataclass
class Candidate:
    news_id: str
    title: str | None = None
    abstract: str = ""
    category: str = ""
    subcategory: str = ""
    entities: list[str] = field(default_factory=list)


class RankingService:
    def __init__(
        self,
        artifacts_path: str | Path,
        model_path: str | Path,
        report_path: str | Path | None = None,
        warm: bool = True,
    ) -> None:
        t0 = time.time()
        self.artifacts_path = Path(artifacts_path)
        self.model_path = Path(model_path)
        self.model = lgb.Booster(model_file=str(model_path))
        self.features = self.model.feature_name()
        missing = set(self.features) - set(FEATURES)
        if missing:
            raise ValueError(f"model needs features this code does not build: {sorted(missing)}")
        self.online = OnlineFeatures(joblib.load(artifacts_path), warm=warm)
        self.report = {}
        if report_path and Path(report_path).exists():
            self.report = json.loads(Path(report_path).read_text())
        self._lock = threading.Lock()
        self.started = time.time()
        self.load_seconds = round(time.time() - t0, 2)
        self.requests = {"rank": 0, "events": 0}
        self.events_ingested = 0
        self.unknown_events = 0
        self.cold_start_requests = 0
        self.articles_registered = 0
        self._latency = deque(maxlen=2000)

    # ------------------------------------------------------------------ actions
    def rank(
        self,
        candidates: list[Candidate],
        user_id: str | None = None,
        history: list[str] | None = None,
        time_ns: int | None = None,
        explain: bool = False,
        top_k: int | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        if not candidates:
            raise ValueError("no candidates to rank")
        with self._lock:
            ids = []
            for c in candidates:
                if c.news_id not in self.online.news_pos:
                    if not c.title:
                        raise KeyError(f"unknown article {c.news_id!r}: send its title to add it")
                    self.online.register_article(
                        c.news_id, c.title, c.abstract, c.category, c.subcategory, c.entities
                    )
                    self.articles_registered += 1
                ids.append(c.news_id)
            ids = list(dict.fromkeys(ids))  # a feed shows each article once
            if time_ns is None:
                time_ns = self.online.clock_ns or time.time_ns()
            profile = self.online.user_profile(user_id, history)
            X = self.online.features(profile, ids, int(time_ns))[self.features]
        scores = self.model.predict(X)
        order = np.argsort(-scores, kind="stable")
        if top_k:
            order = order[:top_k]
        reasons = explain_rows(self.model, X.iloc[order]) if explain else None
        items = []
        for r, i in enumerate(order):
            nid = ids[i]
            item = {"news_id": nid, "rank": r + 1, "score": round(float(scores[i]), 5)}
            m = self.online.meta_for(nid)
            if m is not None:
                item.update(title=m["title"], category=m["category"], subcategory=m["subcategory"])
            if reasons is not None:
                item["reasons"] = reasons[r]
            items.append(item)
        cold = profile.history_len == 0
        latency = (time.perf_counter() - t0) * 1000
        with self._lock:
            self.requests["rank"] += 1
            self.cold_start_requests += int(cold)
            self._latency.append(latency)
        return {
            "user_id": user_id,
            "time": pd.Timestamp(int(time_ns)).isoformat(),
            "cold_start": cold,
            "history_used": profile.history_len,
            "items": items,
            "latency_ms": round(latency, 2),
        }

    def ingest(self, news_ids: list[str], times_ns: list[int], clicked: list[bool]) -> dict:
        with self._lock:
            ok, unknown = self.online.ingest(news_ids, times_ns, clicked)
            self.requests["events"] += 1
            self.events_ingested += ok
            self.unknown_events += unknown
            clock = self.online.clock_ns
        return {
            "ingested": ok,
            "unknown": unknown,
            "clock": None if clock is None else pd.Timestamp(clock).isoformat(),
        }

    def register_live_article(
        self,
        news_id: str,
        title: str,
        category: str,
        subcategory: str,
        first_seen_ns: int | None = None,
    ) -> None:
        with self._lock:
            self.online.register_article(
                news_id,
                title,
                category=category,
                subcategory=subcategory,
                live=True,
                first_seen_ns=first_seen_ns,
            )
            self.articles_registered += 1

    def rewind(self, start_ns: int, end_ns: int) -> None:
        with self._lock:
            self.online.rewind(start_ns, end_ns)

    def popularity_24h(self, news_ids: list[str], time_ns: int) -> np.ndarray:
        """Clicks in the 24 h before ``time_ns`` (the 'most popular' baseline score)."""
        hour = int(time_ns) // NS_PER_HOUR
        with self._lock:
            return np.array(
                [
                    self.online.news_counter.windows(self.online.news_pos[n], hour)[3]
                    if n in self.online.news_pos
                    else 0
                    for n in news_ids
                ],
                dtype=float,
            )

    def article(self, news_id: str) -> dict:
        on = self.online
        if news_id not in on.news_pos:
            raise KeyError(news_id)
        i = on.news_pos[news_id]
        hour = (on.clock_ns or time.time_ns()) // NS_PER_HOUR + 1  # include the current hour
        ia, ca, i24, c24, _, _ = on.news_counter.windows(i, hour)
        out = {
            "news_id": news_id,
            "impressions": ia,
            "clicks": ca,
            "impressions_24h": i24,
            "clicks_24h": c24,
        }
        m = on.meta_for(news_id)
        if m is not None:
            out.update(m)
        return out

    # ------------------------------------------------------------------ info
    def health(self) -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "model": self.model_path.name,
            "articles": len(self.online.news_pos),
            "users": len(self.online.user_pos),
            "clock": None
            if self.online.clock_ns is None
            else pd.Timestamp(self.online.clock_ns).isoformat(),
        }

    def model_info(self) -> dict:
        info = {
            "model": self.model_path.name,
            "trees": self.model.num_trees(),
            "features": self.model.feature_name(),
        }
        for key in ("protocol", "selected", "params", "dev_metrics", "feature_importance"):
            if key in self.report:
                info[key] = self.report[key]
        return info

    def metrics(self) -> dict:
        lat = np.array(self._latency) if self._latency else np.array([np.nan])
        return {
            "uptime_seconds": round(time.time() - self.started, 1),
            "load_seconds": self.load_seconds,
            "requests": dict(self.requests),
            "events_ingested": self.events_ingested,
            "unknown_events": self.unknown_events,
            "cold_start_requests": self.cold_start_requests,
            "articles_registered": self.articles_registered,
            "rank_latency_ms": {
                "p50": None if np.isnan(lat).all() else round(float(np.percentile(lat, 50)), 2),
                "p95": None if np.isnan(lat).all() else round(float(np.percentile(lat, 95)), 2),
                "max": None if np.isnan(lat).all() else round(float(np.max(lat)), 2),
            },
        }


def default_service(name: str = "mind_small", phase: int = 2) -> RankingService:
    return RankingService(
        MODELS_DIR / f"feature_artifacts_{name}.joblib",
        MODELS_DIR / f"lambdarank_{name}_phase{phase}.txt",
        REPORTS_DIR / f"phase{phase}_{name}.json",
    )
