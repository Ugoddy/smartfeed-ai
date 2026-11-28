"""Feature pipeline tests: no leakage from the current hour or later, correct user features."""

from __future__ import annotations

import pandas as pd
import pytest

from smartfeed.data.mind import MindSplit, explode_impressions
from smartfeed.features.build import FEATURES, build_features

NEWS = pd.DataFrame(
    {
        "news_id": ["N1", "N2", "N3"],
        "category": ["sports", "news", "sports"],
        "subcategory": ["golf", "newsus", "soccer"],
        "title": ["golf open final round", "city council vote", "soccer cup final"],
        "abstract": ["", "the council voted", "a late goal"],
        "url": ["", "", ""],
        "title_entities": ['[{"Label": "PGA"}]', "[]", "[]"],
        "abstract_entities": ["[]", "[]", "[]"],
    }
)


def _split(rows: list[tuple], name: str, unit: str = "ns") -> MindSplit:
    beh = pd.DataFrame(rows, columns=["impression_id", "user_id", "time", "history", "impressions"])
    beh["time"] = pd.to_datetime(beh["time"]).astype(f"datetime64[{unit}]")
    beh["history_len"] = beh["history"].str.len()
    return MindSplit(name, NEWS.copy(), beh, explode_impressions(beh))


@pytest.fixture(params=["ns", "us"])
def table(request) -> pd.DataFrame:
    unit = request.param
    train = _split(
        [
            # hour 10: N1 clicked twice, N2 shown and not clicked
            (1, "U1", "2019-11-14 10:05", ["N3"], "N1-1 N2-0"),
            (2, "U2", "2019-11-14 10:40", [], "N1-1 N2-0"),
            # hour 11: N1 shown again
            (3, "U1", "2019-11-14 11:15", ["N3"], "N1-0 N2-1"),
        ],
        "train",
        unit,
    )
    dev = _split([(1, "U1", "2019-11-15 09:00", ["N3"], "N1-1 N3-0")], "dev", unit)
    out, _ = build_features(train, dev)
    return out


def row(table, split, imp, news):
    m = (table["split"] == split) & (table["impression_id"] == imp) & (table["news_id"] == news)
    assert m.sum() == 1
    return table[m].iloc[0]


def test_current_hour_clicks_are_not_counted(table) -> None:
    # Both hour-10 impressions see no history for N1: clicks in the same hour are excluded.
    assert row(table, "train", 1, "N1")["clicks_all"] == 0
    assert row(table, "train", 2, "N1")["clicks_all"] == 0
    assert row(table, "train", 2, "N1")["imps_all"] == 0


def test_earlier_hours_are_counted(table) -> None:
    r = row(table, "train", 3, "N1")
    assert r["imps_all"] == 2 and r["clicks_all"] == 2
    assert r["imps_1h"] == 2 and r["clicks_1h"] == 2
    # dev is 23 h later: still inside the 24 h window, but no longer the last hour
    d = row(table, "dev", 1, "N1")
    assert d["clicks_all"] == 2 and d["clicks_24h"] == 2 and d["clicks_1h"] == 0


def test_user_features(table) -> None:
    r = row(table, "train", 1, "N1")  # U1 history = [N3] (sports)
    assert r["history_len"] == 1
    assert r["cat_affinity"] == pytest.approx(1.0)
    assert r["subcat_affinity"] == pytest.approx(0.0)
    assert row(table, "dev", 1, "N3")["in_history"] == 1
    # U2 has no history: no affinity and no text similarity
    u2 = row(table, "train", 2, "N1")
    assert u2["history_len"] == 0 and u2["cat_affinity"] == 0
    assert pd.isna(u2["title_sim"])


def test_dev_impressions_get_their_own_query_ids(table) -> None:
    assert table.groupby("split", observed=True)["qid"].nunique().to_dict() == {
        "dev": 1,
        "train": 3,
    }
    assert set(FEATURES) <= set(table.columns)
    assert (table["age_hours"] >= 0).all()
