"""Tests for MIND parsing. They use tiny hand-written files so each expected
value can be checked by eye, plus one run over the synthetic sample."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from smartfeed.data.download import extract
from smartfeed.data.mind import (
    explode_impressions,
    load_processed,
    load_split,
    read_behaviors,
    read_news,
    save_processed,
)
from smartfeed.data.sample import make_sample

NEWS = (
    "N1\tsports\tgolf\tPGA Tour winners\tA gallery of recent winners.\thttps://x/1\t[]\t[]\n"
    'N2\tnews\tnewsus\tA "quoted" title\t\thttps://x/2\t[]\t[]\n'
    "N3\tfinance\tmarkets\tStocks rise\tMarkets up.\thttps://x/3\t[]\t[]\n"
)
BEHAVIORS = (
    "1\tU1\t11/13/2019 8:36:57 AM\tN1 N2\tN2-1 N3-0 N1-0\n2\tU2\t11/13/2019 11:05:01 PM\t\tN3-1\n"
)


@pytest.fixture
def split_dir(tmp_path: Path) -> Path:
    d = tmp_path / "MINDtiny_train"
    d.mkdir()
    (d / "news.tsv").write_text(NEWS, encoding="utf-8")
    (d / "behaviors.tsv").write_text(BEHAVIORS, encoding="utf-8")
    return d


def test_read_news_keeps_quotes_and_empty_abstracts(split_dir: Path) -> None:
    news = read_news(split_dir / "news.tsv")
    assert len(news) == 3
    assert news.loc[1, "title"] == 'A "quoted" title'
    assert news.loc[1, "abstract"] == ""
    assert str(news["category"].dtype) == "category"


def test_read_behaviors_parses_time_and_history(split_dir: Path) -> None:
    beh = read_behaviors(split_dir / "behaviors.tsv")
    assert beh.loc[0, "time"] == pd.Timestamp("2019-11-13 08:36:57")
    assert beh.loc[1, "time"] == pd.Timestamp("2019-11-13 23:05:01")
    assert beh.loc[0, "history"] == ["N1", "N2"]
    assert beh.loc[1, "history"] == []  # cold-start user
    assert beh["history_len"].tolist() == [2, 0]


def test_explode_impressions(split_dir: Path) -> None:
    inter = explode_impressions(read_behaviors(split_dir / "behaviors.tsv"))
    assert len(inter) == 4
    first = inter[inter["impression_id"] == 1]
    assert first["news_id"].tolist() == ["N2", "N3", "N1"]
    assert first["clicked"].tolist() == [1, 0, 0]
    assert first["list_pos"].tolist() == [0, 1, 2]
    assert (first["n_candidates"] == 3).all()
    assert inter["clicked"].sum() == 2


def test_explode_handles_unlabelled_test_split() -> None:
    beh = pd.DataFrame(
        {
            "impression_id": [1],
            "user_id": ["U1"],
            "time": [pd.Timestamp("2019-11-20")],
            "history_len": [0],
            "impressions": ["N1 N2"],
        }
    )
    inter = explode_impressions(beh)
    assert inter["clicked"].isna().all()
    assert inter["news_id"].tolist() == ["N1", "N2"]


def test_parquet_round_trip(split_dir: Path, tmp_path: Path) -> None:
    split = load_split(split_dir)
    save_processed(split, tmp_path / "processed")
    again = load_processed(split.name, tmp_path / "processed")
    pd.testing.assert_frame_equal(split.interactions, again.interactions)
    assert again.behaviors.loc[0, "history"].tolist() == ["N1", "N2"]


def test_extract_flattens_nested_zip(split_dir: Path, tmp_path: Path) -> None:
    zp = tmp_path / "MINDtiny_dev.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for name in ("news.tsv", "behaviors.tsv"):
            zf.write(split_dir / name, f"nested/{name}")
    out = extract(zp, tmp_path / "out")
    assert (out / "news.tsv").is_file() and (out / "behaviors.tsv").is_file()


def test_synthetic_sample_matches_mind_contract(tmp_path: Path) -> None:
    paths = make_sample(
        tmp_path, n_users=200, n_news=400, n_train_impressions=500, n_dev_impressions=100
    )
    train, dev = load_split(paths["train"]), load_split(paths["dev"])
    for split in (train, dev):
        clicks = split.interactions.groupby("impression_id")["clicked"].sum()
        assert (clicks >= 1).all()  # every impression has a click, as in MIND
        assert split.interactions["news_id"].isin(split.news["news_id"]).all()
    # dev is strictly later than train: no time leakage
    assert dev.behaviors["time"].min() > train.behaviors["time"].max()
