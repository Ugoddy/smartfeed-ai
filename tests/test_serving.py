"""Serving tests: online features must equal training features, and the API must behave."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from smartfeed.data.mind import load_split
from smartfeed.data.sample import make_sample
from smartfeed.features.build import FEATURES, build_features
from smartfeed.models.ranker import train_ranker
from smartfeed.serving.api import create_app
from smartfeed.serving.online import OnlineFeatures
from smartfeed.serving.service import RankingService


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("serving")
    paths = make_sample(
        root, n_users=300, n_news=600, n_train_impressions=1500, n_dev_impressions=300
    )
    table, artifacts = build_features(load_split(paths["train"]), load_split(paths["dev"]))
    art_path = root / "artifacts.joblib"
    joblib.dump(artifacts, art_path)
    train = table[table["split"] == "train"].drop(columns="split")
    model = train_ranker(train, FEATURES, max_rounds=20).model
    model_path = root / "model.txt"
    model.save_model(str(model_path))
    return table, art_path, model_path


def test_online_features_match_training_exactly(built) -> None:
    """Replay every logged impression in time order; online features must equal offline ones."""
    table, art_path, _ = built
    online = OnlineFeatures(joblib.load(art_path), warm=False)
    rows = table.assign(t=table["time"].astype("datetime64[ns]").astype("int64"))
    first_time = rows.groupby("qid", sort=False)["t"].first().sort_values(kind="stable")
    groups = dict(tuple(rows.groupby("qid", sort=False)))
    checked = 0
    for k, qid in enumerate(first_time.index):
        g = groups[qid]
        if k % 3 == 0:
            prof = online.user_profile(g["user_id"].iloc[0])
            got = online.features(prof, g["news_id"].tolist(), int(g["t"].iloc[0]))
            want = g[FEATURES].reset_index(drop=True)
            pd.testing.assert_frame_equal(got, want, check_dtype=False, atol=1e-6, rtol=0)
            checked += 1
        online.ingest(g["news_id"].tolist(), g["t"].tolist(), g["clicked"].tolist())
    assert checked > 500


@pytest.fixture(scope="module")
def client(built):
    _, art_path, model_path = built
    service = RankingService(art_path, model_path)
    with TestClient(create_app(service)) as c:
        yield c, service


def _some_ids(service, n=8):
    return service.online.ids[:n]


def test_health_and_model(client) -> None:
    c, service = client
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["articles"] == len(service.online.ids)
    m = c.get("/model").json()
    assert set(m["features"]) <= set(FEATURES)


def test_rank_orders_by_score_with_reasons(client) -> None:
    c, service = client
    user = service.online.art.user_ids[0]
    ids = _some_ids(service)
    r = c.post("/rank", json={"user_id": user, "candidates": ids, "explain": True}).json()
    scores = [it["score"] for it in r["items"]]
    assert scores == sorted(scores, reverse=True)
    assert [it["rank"] for it in r["items"]] == list(range(1, len(ids) + 1))
    assert {it["news_id"] for it in r["items"]} == set(ids)
    assert all(1 <= len(it["reasons"]) <= 3 for it in r["items"])
    top = c.post("/rank", json={"user_id": user, "candidates": ids, "top_k": 3}).json()
    assert [it["news_id"] for it in top["items"]] == [it["news_id"] for it in r["items"][:3]]


def test_cold_start_user(client) -> None:
    c, service = client
    r = c.post("/rank", json={"candidates": _some_ids(service)}).json()
    assert r["cold_start"] is True and r["history_used"] == 0
    r2 = c.post(
        "/rank", json={"history": _some_ids(service, 3), "candidates": _some_ids(service)}
    ).json()
    assert r2["cold_start"] is False and r2["history_used"] == 3


def test_unknown_article_needs_title_then_is_registered(client) -> None:
    c, service = client
    bad = c.post("/rank", json={"candidates": ["NEW1"]})
    assert bad.status_code == 422
    new = {
        "news_id": "NEW1",
        "title": "City team wins the final",
        "category": "sports",
        "subcategory": "soccer",
    }
    r = c.post("/rank", json={"candidates": [new, *_some_ids(service, 3)]})
    assert r.status_code == 200
    assert "NEW1" in {it["news_id"] for it in r.json()["items"]}
    assert c.get("/articles/NEW1").json()["category"] == "sports"


def test_events_update_live_popularity(client) -> None:
    c, service = client
    nid = _some_ids(service, 1)[0]
    before = c.get(f"/articles/{nid}").json()
    t = pd.Timestamp(service.online.clock_ns).isoformat()
    out = c.post(
        "/events",
        json={
            "events": [
                {"news_id": nid, "time": t, "clicked": True},
                {"news_id": nid, "time": t, "clicked": False},
                {"news_id": "NOPE", "time": t, "clicked": True},
            ]
        },
    ).json()
    assert out["ingested"] == 2 and out["unknown"] == 1
    after = c.get(f"/articles/{nid}").json()
    assert after["impressions"] == before["impressions"] + 2
    assert after["clicks"] == before["clicks"] + 1
    assert c.get("/articles/NOPE").status_code == 404


def test_metrics_count_requests(client) -> None:
    c, _ = client
    m = c.get("/metrics").json()
    assert m["requests"]["rank"] >= 1
    assert m["rank_latency_ms"]["p50"] is not None
    assert np.isfinite(m["rank_latency_ms"]["p95"])
