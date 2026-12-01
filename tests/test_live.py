"""Live layer tests: Bluesky parsing and filters, the consumer, and the MIND replay."""

from __future__ import annotations

import importlib.util
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from smartfeed.evaluation.metrics import ranking_metrics
from smartfeed.features.build import FEATURES
from smartfeed.live.bluesky import (
    BlueskyConsumer,
    LiveStore,
    parse_event,
    post_uri,
    rule_filter,
)
from smartfeed.live.classifier import Prediction
from smartfeed.live.replay import ReplayRunner, impression_metrics
from smartfeed.serving.api import create_app
from smartfeed.serving.service import RankingService

NEWS_TEXT = "The city council approved the new transport budget after a long debate on Tuesday"


def v1_post(rkey="3abc", text=NEWS_TEXT, did="did:plc:alice", **record):
    record.setdefault("createdAt", pd.Timestamp.now("UTC").isoformat())
    return json.dumps(
        {
            "did": did,
            "time_us": 1_732_800_000_000_000,
            "kind": "commit",
            "commit": {
                "rev": "x",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "rkey": rkey,
                "cid": "c",
                "record": {
                    "$type": "app.bsky.feed.post",
                    "text": text,
                    "langs": ["en"],
                    "createdAt": "2024-11-28T12:00:00.000Z",
                    **record,
                },
            },
        }
    )


def v2_like(subject):
    return json.dumps(
        {
            "$type": "message",
            "payload": {
                "$type": "network.bsky.jetstream.subscribeEvents#commit",
                "did": "did:plc:bob",
                "seq": 1,
                "time": "2024-11-28T12:05:00Z",
                "operation": "create",
                "collection": "app.bsky.feed.like",
                "rkey": "l1",
                "rev": "r",
                "cid": "c",
                "record": {
                    "$type": "app.bsky.feed.like",
                    "createdAt": "2024-11-28T12:05:00Z",
                    "subject": {"cid": "c", "uri": subject},
                },
            },
        }
    )


def test_parse_v1_post_and_v2_like() -> None:
    ev = parse_event(v1_post(createdAt="2024-11-28T12:00:00.000Z"))
    assert ev.kind == "post" and ev.did == "did:plc:alice" and ev.rkey == "3abc"
    assert ev.time_ns == pd.Timestamp("2024-11-28T12:00:00").value
    uri = post_uri("did:plc:alice", "3abc")
    like = parse_event(v2_like(uri))
    assert like.kind == "like" and like.subject_uri == uri
    deleted = json.loads(v1_post())
    deleted["commit"]["operation"] = "delete"
    assert parse_event(deleted) is None
    assert parse_event({"kind": "identity", "did": "x"}) is None


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        ({"text": NEWS_TEXT, "langs": ["en"], "reply": {"root": {}}}, "reply"),
        ({"text": NEWS_TEXT, "langs": ["de"]}, "not_english"),
        (
            {"text": NEWS_TEXT, "langs": ["en"], "labels": {"values": [{"val": "porn"}]}},
            "content_label",
        ),
        ({"text": "so true", "langs": ["en"]}, "too_short"),
        (
            {"text": "this is some nsfw content you should see right now", "langs": ["en"]},
            "blocked_word",
        ),
        ({"text": NEWS_TEXT, "langs": ["en-GB"]}, None),
    ],
)
def test_rule_filter(record, reason) -> None:
    assert rule_filter(record) == reason


class FakeClassifier:
    """Confident on texts mentioning 'council', not confident otherwise."""

    def predict(self, texts):
        return [Prediction("news", "newsus", 0.9 if "council" in t else 0.2) for t in texts]


@pytest.fixture
def service(built):
    _, art_path, model_path = built
    return RankingService(art_path, model_path)


def test_consumer_keeps_news_posts_and_counts_likes(service) -> None:
    store = LiveStore()
    consumer = BlueskyConsumer(service, FakeClassifier(), store, threshold=0.5)
    assert consumer.handle(v1_post("k1")) == "kept"
    assert (
        consumer.handle(
            v1_post("k2", text="Lovely sunny morning with my dog in the park and a coffee in hand")
        )
        == "not_news_like"
    )
    uri = post_uri("did:plc:alice", "k1")
    assert uri in service.online.news_pos
    assert consumer.handle(v2_like(uri)) == "like"
    assert consumer.handle(v2_like("at://someone/else/1")) == "like_other"
    stats = store.stats()
    assert stats["posts_kept"] == 1 and stats["likes_on_kept_posts"] == 1
    assert consumer.handle(v1_post("k3", createdAt="2024-01-01T00:00:00Z")) == "old_post"
    swear = "The council meeting about the transport budget was run by total dipshits tonight"
    if importlib.util.find_spec("better_profanity"):
        assert consumer.handle(v1_post("k4", text=swear)) == "profanity"
    assert stats["rejected"] == {"not_news_like": 1}
    assert store.posts[uri].likes == 1
    assert service.article(uri)["clicks"] == 1


def _replay_frame(table: pd.DataFrame) -> pd.DataFrame:
    dev = table[table["split"] == "dev"]
    g = dev.groupby("qid", sort=False)
    return pd.DataFrame(
        {
            "user_id": g["user_id"].first(),
            "time": g["time"].first(),
            "news_ids": g["news_id"].agg(list),
            "clicked": g["clicked"].agg(lambda s: [int(x) for x in s]),
        }
    ).reset_index(drop=True)


def test_full_replay_reproduces_offline_metrics(built, service) -> None:
    """Replaying the dev day through the live service must score exactly like offline."""
    table, _, model_path = built
    dev = table[table["split"] == "dev"]
    model = lgb.Booster(model_file=str(model_path))
    offline = ranking_metrics(
        dev["qid"].to_numpy(), dev["clicked"].to_numpy(), model.predict(dev[FEATURES])
    )
    runner = ReplayRunner(service, _replay_frame(table))
    status = runner.run_sync()
    assert status["feeds_replayed"] == len(runner.df)
    assert status["feeds_scored"] == offline["impressions"]
    for k in ("auc", "mrr", "ndcg@10"):
        # scores are rounded to 5 decimals in API responses; allow a hair of difference
        assert status["cumulative"]["model"][k] == pytest.approx(offline[k], abs=2e-3)
    assert status["hourly"] and runner.recent_feeds(1)[0]["items"]


def test_impression_metrics_matches_definition() -> None:
    rng = np.random.default_rng(0)
    m = impression_metrics(np.array([0, 1, 0, 0]), np.array([0.9, 0.8, 0.1, 0.0]), rng)
    assert m["mrr"] == pytest.approx(0.5) and m["hit@3"] == 1.0
    assert m["auc"] == pytest.approx(2 / 3)
    assert impression_metrics(np.array([1, 1]), np.array([0.1, 0.2]), rng) is None


def test_live_and_replay_endpoints(built, service, monkeypatch, tmp_path) -> None:
    table, _, _ = built
    replay_file = tmp_path / "replay.parquet"
    _replay_frame(table).to_parquet(replay_file)
    monkeypatch.setenv("SMARTFEED_REPLAY", str(replay_file))
    with TestClient(create_app(service, live=True, bluesky=False)) as c:
        personas = c.get("/live/personas").json()
        assert (
            "Sports fan" in personas and personas["New visitor (no history)"]["history_size"] == 0
        )
        assert c.get("/live/stats").json()["stream_enabled"] is False
        # feed some posts into the live store through a consumer, as the stream would
        app = c.app
        consumer = BlueskyConsumer(service, FakeClassifier(), app.state.live_store)
        for k in range(5):
            consumer.handle(
                v1_post(
                    f"p{k}",
                    text=f"{NEWS_TEXT} number {k}",
                    did=f"did:plc:p{k}",
                    createdAt=pd.Timestamp.now("UTC").isoformat(),
                )
            )
        feed = c.get("/live/feed", params={"persona": "Sports fan", "k": 3}).json()
        assert feed["candidates"] == 5 and len(feed["items"]) == 3
        assert feed["items"][0]["url"].startswith("https://bsky.app/profile/")
        assert c.get("/live/feed", params={"persona": "nobody"}).status_code == 404

        started = c.post("/replay/start", json={"speed": 2000, "limit": 40}).json()
        assert started["running"] is True
        for _ in range(100):
            s = c.get("/replay/status").json()
            if not s["running"]:
                break
            time.sleep(0.05)
        assert s["feeds_replayed"] == 40 and s["cumulative"]["model"]["auc"] > 0
        assert len(c.get("/replay/recent", params={"n": 3}).json()) == 3


@pytest.mark.parametrize(
    ("text", "is_spam"),
    [
        ("Steelers 7 Ben Roethlisberger Red Men's Stitched NFL Elite QB Practice Jersey", True),
        (
            "Men's Steelers 30 James Conner Black 2018 Limited NFL Jersey SportsJersey Jersey",
            True,
        ),
        (
            "Arsenal unveil the new home jersey for the men's team ahead of next season's opener",
            False,
        ),
        ("Huge Black Friday deal: 40% off all hoodies, use code SAVE40 at checkout today", True),
        ("New vintage dresses in stock now, shop the collection at our store, link in bio", True),
        ("Oil prices jump to $85 a barrel after OPEC signals further production cuts", False),
        ("The council approved a £2m budget for new cycle lanes after a long debate", False),
        ("Black Friday sales fell 3% in the UK this year as shoppers cut back on spending", False),
    ],
)
def test_spam_filter_drops_adverts_not_news(text, is_spam) -> None:
    assert (rule_filter({"text": text, "langs": ["en"]}) == "spam") is is_spam


def test_spam_filter_catches_shop_links() -> None:
    record = {
        "text": NEWS_TEXT,
        "langs": ["en"],
        "embed": {"external": {"uri": "https://www.etsy.com/listing/123"}},
    }
    assert rule_filter(record) == "spam"


def test_author_flood_limit(service) -> None:
    consumer = BlueskyConsumer(service, FakeClassifier(), LiveStore())
    results = []
    for k in range(5):  # same author (v1_post uses one DID), five news posts in a row
        results.append(consumer.handle(v1_post(f"f{k}", text=f"{NEWS_TEXT} update {k}")))
    assert results == ["kept"] * 3 + ["spam"] * 2
