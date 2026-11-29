"""Replay the MIND dev day (Nov 15, 2019) through the live ranking service.

Every logged feed is replayed in time order, exactly as if it were happening now:

1. the service ranks the feed's candidates for that user, using only what it has seen so far
2. the real clicks for that feed are revealed and scored against the ranking
3. the outcomes are sent back as events, so popularity features update for later feeds

Before starting, the service forgets the dev day's activity (``rewind``), so the replay
rebuilds it event by event. Because the features are computed exactly as in training, a full
replay reproduces the offline dev-day results; the dashboard shows them accumulating live,
next to a "most popular in the last 24 h" baseline.

Usage (build the replay file once):
    python -m smartfeed.live.replay --build
"""

from __future__ import annotations

import argparse
import threading
import time
from collections import deque

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from smartfeed.config import MODELS_DIR, PROCESSED_DIR
from smartfeed.features.build import NS_PER_HOUR

METRIC_NAMES = ["auc", "mrr", "ndcg@5", "ndcg@10", "hit@3"]


def replay_path(name: str = "mind_small"):
    return MODELS_DIR / f"replay_{name}.parquet"


def build_replay_file(name: str = "mind_small") -> pd.DataFrame:
    """One row per dev impression: time, user, candidate ids and click labels (time order)."""
    split = "MINDsmall_dev" if name == "mind_small" else "sample_dev"
    inter = pd.read_parquet(
        PROCESSED_DIR / split / "interactions.parquet",
        columns=["impression_id", "user_id", "time", "news_id", "clicked"],
    )
    grp = inter.groupby("impression_id", sort=False)
    df = (
        pd.DataFrame(
            {
                "user_id": grp["user_id"].first(),
                "time": grp["time"].first(),
                "news_ids": grp["news_id"].agg(list),
                "clicked": grp["clicked"].agg(lambda s: [int(x) for x in s]),
            }
        )
        .reset_index()
        .sort_values(["time", "impression_id"], kind="stable")
        .reset_index(drop=True)
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(replay_path(name), index=False)
    return df


def impression_metrics(y: np.ndarray, scores: np.ndarray, rng: np.random.Generator) -> dict | None:
    """MIND metrics for one feed (same definitions as ``evaluation.metrics``)."""
    y = np.asarray(y, dtype=float)
    p = y.sum()
    if p == 0 or p == len(y):
        return None
    s = np.asarray(scores, dtype=float)
    ranks = rankdata(s)  # average ranks for ties
    auc = (ranks[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p))
    jitter = s + rng.uniform(0, 1e-9, len(s)) * np.maximum(1.0, np.abs(s))
    order = np.argsort(-jitter, kind="stable")
    yo = y[order]
    pos = np.arange(1, len(y) + 1)
    out = {"auc": auc, "mrr": float((yo / pos).sum() / p)}
    for k in (5, 10):
        dcg = float((yo[:k] / np.log2(pos[:k] + 1)).sum())
        ideal = float((1 / np.log2(np.arange(1, int(min(p, k)) + 1) + 1)).sum())
        out[f"ndcg@{k}"] = dcg / ideal
    out["hit@3"] = float(yo[:3].max())
    return out


class ReplayRunner:
    def __init__(self, service, replay: pd.DataFrame) -> None:
        self.service = service
        self.df = replay.sort_values("time", kind="stable").reset_index(drop=True)
        self.times = self.df["time"].astype("datetime64[ns]").astype("int64").to_numpy()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._reset(0)

    def _reset(self, limit: int) -> None:
        self.position = 0
        self.limit = limit
        self.running = False
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.speed = 0.0
        self.sums = {
            "model": dict.fromkeys(METRIC_NAMES, 0.0),
            "popular": dict.fromkeys(METRIC_NAMES, 0.0),
        }
        self.scored = 0
        self.hourly: dict[int, dict] = {}
        self.recent: deque = deque(maxlen=10)
        self.rng = np.random.default_rng(0)

    # ------------------------------------------------------------- control
    def start(self, speed: float = 25.0, limit: int | None = None) -> dict:
        """Replay ``limit`` feeds (default: the whole day) at ``speed`` feeds per second."""
        if self.running:
            return self.status()
        n = len(self.df) if not limit else min(int(limit), len(self.df))
        with self._lock:
            self._reset(n)
            self.speed = float(speed)
        self.service.rewind(int(self.times[0]), int(self.times[-1]))
        self._stop.clear()
        self.running, self.started_at = True, time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="mind-replay")
        self._thread.start()
        return self.status()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.status()

    def run_sync(self, limit: int | None = None) -> dict:
        """Replay without pausing, in this thread (tests and batch checks)."""
        n = len(self.df) if not limit else min(int(limit), len(self.df))
        self._reset(n)
        self.service.rewind(int(self.times[0]), int(self.times[-1]))
        self.running, self.started_at = True, time.time()
        self._stop.clear()
        self.speed = 0.0
        self._loop()
        return self.status()

    # ------------------------------------------------------------- work
    def _step(self, i: int) -> None:
        from smartfeed.serving.service import Candidate

        row = self.df.iloc[i]
        t = int(self.times[i])
        ids = list(row["news_ids"])
        y = np.asarray(row["clicked"], dtype=float)
        res = self.service.rank([Candidate(n) for n in ids], user_id=row["user_id"], time_ns=t)
        by_id = {it["news_id"]: it for it in res["items"]}
        model = np.array([by_id[n]["score"] for n in ids])
        popular = self.service.popularity_24h(ids, t)
        mm = impression_metrics(y, model, self.rng)
        pm = impression_metrics(y, popular, self.rng)
        self.service.ingest(ids, [t] * len(ids), [bool(c) for c in y])
        with self._lock:
            self.position = i + 1
            if mm is not None and pm is not None:
                self.scored += 1
                hour = t // NS_PER_HOUR
                h = self.hourly.setdefault(
                    hour,
                    {
                        "feeds": 0,
                        "model": dict.fromkeys(METRIC_NAMES, 0.0),
                        "popular": dict.fromkeys(METRIC_NAMES, 0.0),
                    },
                )
                h["feeds"] += 1
                for k in METRIC_NAMES:
                    self.sums["model"][k] += mm[k]
                    self.sums["popular"][k] += pm[k]
                    h["model"][k] += mm[k]
                    h["popular"][k] += pm[k]
            top = res["items"][:10]
            clicked = {n for n, c in zip(ids, y, strict=True) if c}
            self.recent.appendleft(
                {
                    "time": pd.Timestamp(t).isoformat(),
                    "user_id": row["user_id"],
                    "candidates": len(ids),
                    "clicks": int(y.sum()),
                    "history_used": res["history_used"],
                    "ndcg@10": None if mm is None else round(mm["ndcg@10"], 4),
                    "items": [
                        {
                            "rank": it["rank"],
                            "news_id": it["news_id"],
                            "title": it.get("title"),
                            "category": it.get("category"),
                            "score": it["score"],
                            "clicked": it["news_id"] in clicked,
                        }
                        for it in top
                    ],
                    "clicked_ranks": sorted(
                        it["rank"] for it in res["items"] if it["news_id"] in clicked
                    ),
                }
            )

    def _loop(self) -> None:
        try:
            for i in range(self.position, self.limit):
                if self._stop.is_set():
                    break
                t0 = time.perf_counter()
                self._step(i)
                if self.speed > 0:
                    time.sleep(max(0.0, 1.0 / self.speed - (time.perf_counter() - t0)))
        finally:
            self.running = False
            self.finished_at = time.time()

    # ------------------------------------------------------------- report
    def status(self) -> dict:
        with self._lock:
            n = max(self.scored, 1)
            cum = {who: {k: round(v / n, 4) for k, v in s.items()} for who, s in self.sums.items()}
            hourly = [
                {
                    "hour": pd.Timestamp(h * NS_PER_HOUR).isoformat(),
                    "feeds": v["feeds"],
                    **{f"model_{k}": round(v["model"][k] / v["feeds"], 4) for k in METRIC_NAMES},
                    **{
                        f"popular_{k}": round(v["popular"][k] / v["feeds"], 4) for k in METRIC_NAMES
                    },
                }
                for h, v in sorted(self.hourly.items())
            ]
            elapsed = (self.finished_at or time.time()) - self.started_at if self.started_at else 0
            pos = self.position
        return {
            "running": self.running,
            "dataset": "MIND-small dev day (Nov 15, 2019), replayed",
            "feeds_total": len(self.df),
            "feeds_planned": self.limit,
            "feeds_replayed": pos,
            "feeds_scored": self.scored,
            "sim_time": None if pos == 0 else pd.Timestamp(int(self.times[pos - 1])).isoformat(),
            "speed_target": self.speed,
            "feeds_per_second": round(pos / elapsed, 1) if elapsed > 0 else None,
            "cumulative": cum if self.scored else None,
            "hourly": hourly,
        }

    def recent_feeds(self, n: int = 5) -> list[dict]:
        with self._lock:
            return list(self.recent)[:n]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MIND replay utilities")
    parser.add_argument("--build", action="store_true", help="write the replay file")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args(argv)
    name = "sample" if args.sample else "mind_small"
    if args.build:
        df = build_replay_file(name)
        print(f"{len(df):,} feeds -> {replay_path(name)}")


if __name__ == "__main__":
    main()
