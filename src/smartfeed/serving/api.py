"""FastAPI app for the SmartFeed ranking service.

Run locally:
    uvicorn smartfeed.serving.api:app --port 8000
    open http://localhost:8000/docs     # interactive API docs

Configuration (environment variables):
    SMARTFEED_ARTIFACTS   feature artifacts (default models/feature_artifacts_mind_small.joblib)
    SMARTFEED_MODEL       LightGBM model    (default models/lambdarank_mind_small_phase2.txt,
                          the best model on the dev day; see notebook 03)
    SMARTFEED_REPORT      training report   (default reports/phase2_mind_small.json)

Endpoints:
    GET  /health            liveness + what is loaded
    GET  /model             model details and its dev-day metrics
    GET  /metrics           request counts, latency percentiles, events ingested
    POST /rank              rank candidate articles for a user (optionally with reasons)
    POST /events            report what was shown and clicked (updates live popularity)
    GET  /articles/{id}     article details and live popularity

Live layer (Phase 5):
    GET  /live/personas     demo readers and their topics
    GET  /live/feed         latest Bluesky posts ranked for a persona (demo, not measured)
    GET  /live/stats        Bluesky stream status and filter counts
    POST /replay/start      replay the MIND dev day through the service
    POST /replay/stop
    GET  /replay/status     replay progress and live model-vs-baseline metrics
    GET  /replay/recent     the last few replayed feeds with their real clicks

    SMARTFEED_BLUESKY=0 turns the Bluesky stream off (it is on by default).
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from smartfeed import __version__
from smartfeed.config import MODELS_DIR, REPORTS_DIR
from smartfeed.serving.service import Candidate, RankingService

# ----------------------------------------------------------------------------- schemas


class Article(BaseModel):
    news_id: str = Field(examples=["N55689"])
    title: str | None = Field(None, description="required only for articles the API has not seen")
    abstract: str = ""
    category: str = ""
    subcategory: str = ""
    entities: list[str] = Field(default_factory=list, description="Wikidata ids, e.g. Q312")


class RankRequest(BaseModel):
    user_id: str | None = Field(None, examples=["U13740"])
    history: list[str] | None = Field(
        None, description="article ids the user clicked before; overrides the stored history"
    )
    candidates: list[str | Article] = Field(
        min_length=1, max_length=500, examples=[["N55689", "N35729", "N33632"]]
    )
    time: datetime | None = Field(None, description="defaults to the service clock")
    explain: bool = False
    top_k: int | None = Field(None, ge=1, le=500)


class Reason(BaseModel):
    feature: str
    label: str
    value: float | None
    contribution: float
    direction: str


class RankedItem(BaseModel):
    news_id: str
    rank: int
    score: float
    title: str | None = None
    category: str | None = None
    subcategory: str | None = None
    reasons: list[Reason] | None = None


class RankResponse(BaseModel):
    user_id: str | None
    time: str
    cold_start: bool
    history_used: int
    items: list[RankedItem]
    latency_ms: float


class ReplayRequest(BaseModel):
    speed: float = Field(25.0, gt=0, le=2000, description="feeds per second")
    limit: int | None = Field(None, ge=1, description="stop after this many feeds")


class Event(BaseModel):
    news_id: str
    time: datetime
    clicked: bool = False


class EventsRequest(BaseModel):
    events: list[Event] = Field(min_length=1, max_length=50_000)


# ----------------------------------------------------------------------------- app


def _ns(t: datetime) -> int:
    ts = pd.Timestamp(t)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return int(ts.value)


def load_service() -> RankingService:
    return RankingService(
        os.environ.get("SMARTFEED_ARTIFACTS", MODELS_DIR / "feature_artifacts_mind_small.joblib"),
        os.environ.get("SMARTFEED_MODEL", MODELS_DIR / "lambdarank_mind_small_phase2.txt"),
        os.environ.get("SMARTFEED_REPORT", REPORTS_DIR / "phase2_mind_small.json"),
    )


log = logging.getLogger("smartfeed.api")


def start_live_layer(app: FastAPI, bluesky: bool) -> None:
    """Attach the MIND replay runner and (optionally) the Bluesky consumer, if their files exist."""
    import joblib
    import pandas as pd

    from smartfeed.live.bluesky import BlueskyConsumer, LiveStore, build_personas
    from smartfeed.live.classifier import classifier_path
    from smartfeed.live.replay import ReplayRunner, replay_path

    service = app.state.service
    name = os.environ.get("SMARTFEED_DATASET", "mind_small")
    app.state.personas = build_personas(service.online)
    app.state.replay = None
    rp = Path(os.environ.get("SMARTFEED_REPLAY", replay_path(name)))
    if rp.exists():
        app.state.replay = ReplayRunner(service, pd.read_parquet(rp))
    app.state.live_store = LiveStore()
    app.state.consumer = None
    cp = Path(os.environ.get("SMARTFEED_CLASSIFIER", classifier_path(name)))
    if bluesky and cp.exists():
        app.state.consumer = BlueskyConsumer(service, joblib.load(cp), app.state.live_store)
        app.state.consumer.start()
    elif bluesky:
        log.warning("topic classifier %s missing: Bluesky stream not started", cp)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "service", None) is None:
        app.state.service = load_service()
    if getattr(app.state, "live", False):
        start_live_layer(app, app.state.bluesky)
    yield
    consumer = getattr(app.state, "consumer", None)
    if consumer is not None:
        consumer.stop()
    runner = getattr(app.state, "replay", None)
    if runner is not None:
        runner.stop()


def create_app(
    service: RankingService | None = None, live: bool = True, bluesky: bool = True
) -> FastAPI:
    app = FastAPI(
        title="SmartFeed AI ranking API",
        version=__version__,
        description="Personalised news feed ranking (LightGBM LambdaRank trained on MIND).",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.live = live
    app.state.bluesky = bluesky

    def svc(request: Request) -> RankingService:
        return request.app.state.service

    @app.get("/health")
    def health(request: Request) -> dict:
        return svc(request).health()

    @app.get("/model")
    def model(request: Request) -> dict:
        return svc(request).model_info()

    @app.get("/metrics")
    def metrics(request: Request) -> dict:
        return svc(request).metrics()

    @app.post("/rank", response_model=RankResponse)
    def rank(body: RankRequest, request: Request) -> dict:
        cands = [
            Candidate(c) if isinstance(c, str) else Candidate(**c.model_dump())
            for c in body.candidates
        ]
        try:
            return svc(request).rank(
                cands,
                user_id=body.user_id,
                history=body.history,
                time_ns=None if body.time is None else _ns(body.time),
                explain=body.explain,
                top_k=body.top_k,
            )
        except KeyError as exc:
            raise HTTPException(status_code=422, detail=str(exc.args[0])) from exc

    @app.post("/events")
    def events(body: EventsRequest, request: Request) -> dict:
        return svc(request).ingest(
            [e.news_id for e in body.events],
            [_ns(e.time) for e in body.events],
            [e.clicked for e in body.events],
        )

    @app.get("/articles/{news_id}")
    def article(news_id: str, request: Request) -> dict:
        try:
            return svc(request).article(news_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown article {news_id}") from exc

    # ------------------------------------------------------------- live layer
    def _runner(request: Request):
        runner = getattr(request.app.state, "replay", None)
        if runner is None:
            raise HTTPException(
                503, "replay file missing: run python -m smartfeed.live.replay --build"
            )
        return runner

    @app.post("/replay/start")
    def replay_start(body: ReplayRequest, request: Request) -> dict:
        return _runner(request).start(body.speed, body.limit)

    @app.post("/replay/stop")
    def replay_stop(request: Request) -> dict:
        return _runner(request).stop()

    @app.get("/replay/status")
    def replay_status(request: Request) -> dict:
        return _runner(request).status()

    @app.get("/replay/recent")
    def replay_recent(request: Request, n: int = 5) -> list[dict]:
        return _runner(request).recent_feeds(min(max(n, 1), 10))

    @app.get("/live/personas")
    def live_personas(request: Request) -> dict:
        from smartfeed.live.bluesky import PERSONAS

        personas = getattr(request.app.state, "personas", {})
        return {
            name: {"topics": PERSONAS.get(name, []), "history_size": len(h)}
            for name, h in personas.items()
        }

    @app.get("/live/stats")
    def live_stats(request: Request) -> dict:
        store = getattr(request.app.state, "live_store", None)
        if store is None:
            raise HTTPException(503, "live layer not running")
        stats = store.stats()
        stats["stream_enabled"] = getattr(request.app.state, "consumer", None) is not None
        return stats

    @app.get("/live/feed")
    def live_feed(
        request: Request,
        persona: str = "Sports fan",
        k: int = 20,
        explain: bool = True,
        max_age_min: float = 180,
    ) -> dict:
        store = getattr(request.app.state, "live_store", None)
        personas = getattr(request.app.state, "personas", {})
        if store is None:
            raise HTTPException(503, "live layer not running")
        if persona not in personas:
            raise HTTPException(404, f"unknown persona {persona!r}")
        service = svc(request)
        posts = [p for p in store.recent(300, max_age_min) if p.uri in service.online.news_pos]
        base = {
            "persona": persona,
            "note": "Live Bluesky posts ranked by a model trained on "
            "MIND news clicks: a demo, not a measured result. Likes count as clicks.",
        }
        if not posts:
            return {**base, "candidates": 0, "items": []}
        res = service.rank(
            [Candidate(p.uri) for p in posts],
            history=personas[persona],
            time_ns=time.time_ns(),
            explain=explain,
            top_k=min(max(k, 1), 100),
        )
        by_uri = {p.uri: p for p in posts}
        now = time.time_ns()
        items = []
        for it in res["items"]:
            p = by_uri[it["news_id"]]
            items.append(
                {
                    **it,
                    "title": None,
                    "text": p.text,
                    "url": p.url,
                    "likes": p.likes,
                    "confidence": p.confidence,
                    "category": p.category,
                    "subcategory": p.subcategory,
                    "age_minutes": round((now - p.created_ns) / 6e10, 1),
                }
            )
        return {**base, "candidates": len(posts), "latency_ms": res["latency_ms"], "items": items}

    return app


app = create_app(bluesky=os.environ.get("SMARTFEED_BLUESKY", "1") != "0")
