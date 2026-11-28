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
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "service", None) is None:
        app.state.service = load_service()
    yield


def create_app(service: RankingService | None = None) -> FastAPI:
    app = FastAPI(
        title="SmartFeed AI ranking API",
        version=__version__,
        description="Personalised news feed ranking (LightGBM LambdaRank trained on MIND).",
        lifespan=lifespan,
    )
    app.state.service = service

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

    return app


app = create_app()
