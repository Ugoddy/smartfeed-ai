"""Parse the raw MIND files into tidy pandas tables.

MIND ships two tab-separated files per split:

news.tsv       one row per article
               news_id, category, subcategory, title, abstract, url,
               title_entities, abstract_entities

behaviors.tsv  one row per *impression* (one time a feed was shown to a user)
               impression_id, user_id, time, history, impressions
               history     = space-separated IDs of articles the user clicked earlier
               impressions = space-separated "NewsID-label" pairs, label 1 = clicked

For ranking we need one row per (impression, candidate article), which is what
:func:`explode_impressions` produces. That long table is the core training table
for every later phase.

Run ``python -m smartfeed.data.mind`` to convert the raw files to Parquet.
"""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from smartfeed.config import MIND_SPLITS, PROCESSED_DIR, RAW_DIR, SAMPLE_DIR, mind_split_dir

log = logging.getLogger(__name__)

NEWS_COLUMNS = [
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
]
BEHAVIOR_COLUMNS = ["impression_id", "user_id", "time", "history", "impressions"]
MIND_TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def _read_tsv(path: Path, names: list[str]) -> pd.DataFrame:
    # QUOTE_NONE matters: titles contain stray quote characters, and the default
    # parser would silently merge rows.
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=names,
        quoting=csv.QUOTE_NONE,
        dtype=str,
        na_filter=False,
        encoding="utf-8",
    )


def read_news(path: str | Path) -> pd.DataFrame:
    """Read ``news.tsv``. Empty abstracts stay as empty strings."""
    news = _read_tsv(Path(path), NEWS_COLUMNS)
    for col in ("category", "subcategory"):
        news[col] = news[col].astype("category")
    return news


def read_behaviors(path: str | Path) -> pd.DataFrame:
    """Read ``behaviors.tsv`` and parse time and history.

    Adds ``history`` as a list of news IDs and ``history_len`` for convenience.
    ``impressions`` is left as the raw string; use :func:`explode_impressions`.
    """
    beh = _read_tsv(Path(path), BEHAVIOR_COLUMNS)
    beh["impression_id"] = beh["impression_id"].astype("int64")
    beh["time"] = pd.to_datetime(beh["time"], format=MIND_TIME_FORMAT)
    beh["history"] = beh["history"].str.split().apply(lambda x: x if isinstance(x, list) else [])
    beh["history_len"] = beh["history"].str.len().astype("int32")
    return beh


def explode_impressions(behaviors: pd.DataFrame) -> pd.DataFrame:
    """One row per (impression, candidate article).

    Columns: impression_id, user_id, time, news_id, clicked, list_pos, n_candidates,
    history_len.

    ``list_pos`` is the article's index in the logged list. MIND does not document
    this as the on-screen position, so treat it as an ID, not a position feature.
    ``clicked`` is missing (<NA>) for the unlabelled MIND-large test split.
    """
    base = behaviors[["impression_id", "user_id", "time", "history_len", "impressions"]].copy()
    base["candidate"] = base["impressions"].str.split()
    base = base.drop(columns="impressions").explode("candidate", ignore_index=True)
    base = base[base["candidate"].notna()]

    parts = base["candidate"].str.rsplit("-", n=1, expand=True)
    if parts.shape[1] == 1:  # no labels at all (test split)
        parts[1] = None
    base["news_id"] = parts[0]
    base["clicked"] = pd.to_numeric(parts[1], errors="coerce").astype("Int8")
    base = base.drop(columns="candidate")

    grp = base.groupby("impression_id", sort=False)
    base["list_pos"] = grp.cumcount().astype("int16")
    base["n_candidates"] = grp["news_id"].transform("size").astype("int16")
    cols = [
        "impression_id",
        "user_id",
        "time",
        "news_id",
        "clicked",
        "list_pos",
        "n_candidates",
        "history_len",
    ]
    return base[cols].reset_index(drop=True)


@dataclass
class MindSplit:
    """The three tables for one split."""

    name: str
    news: pd.DataFrame
    behaviors: pd.DataFrame
    interactions: pd.DataFrame

    def summary(self) -> dict[str, float]:
        inter = self.interactions
        return {
            "articles": len(self.news),
            "users": self.behaviors["user_id"].nunique(),
            "impressions": len(self.behaviors),
            "candidate_rows": len(inter),
            "clicks": int(inter["clicked"].sum()),
            "ctr": float(inter["clicked"].mean()),
            "start": str(self.behaviors["time"].min()),
            "end": str(self.behaviors["time"].max()),
        }


def load_split(split_dir: str | Path, name: str | None = None) -> MindSplit:
    """Load a raw split folder (containing behaviors.tsv and news.tsv)."""
    split_dir = Path(split_dir)
    news = read_news(split_dir / "news.tsv")
    behaviors = read_behaviors(split_dir / "behaviors.tsv")
    interactions = explode_impressions(behaviors)
    return MindSplit(name or split_dir.name, news, behaviors, interactions)


def save_processed(split: MindSplit, out_dir: Path = PROCESSED_DIR) -> Path:
    """Write a split to ``out_dir/<name>/{news,behaviors,interactions}.parquet``."""
    target = out_dir / split.name
    target.mkdir(parents=True, exist_ok=True)
    split.news.to_parquet(target / "news.parquet", index=False)
    split.behaviors.drop(columns="impressions").to_parquet(
        target / "behaviors.parquet", index=False
    )
    split.interactions.to_parquet(target / "interactions.parquet", index=False)
    return target


def load_processed(name: str, root: Path = PROCESSED_DIR) -> MindSplit:
    """Load a split saved by :func:`save_processed` (much faster than re-parsing TSVs)."""
    src = root / name
    return MindSplit(
        name,
        pd.read_parquet(src / "news.parquet"),
        pd.read_parquet(src / "behaviors.parquet"),
        pd.read_parquet(src / "interactions.parquet"),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert raw MIND TSVs to Parquet")
    parser.add_argument("--split", nargs="+", default=list(MIND_SPLITS), choices=MIND_SPLITS)
    parser.add_argument("--size", default="small", choices=("small", "large"))
    parser.add_argument(
        "--sample", action="store_true", help="process the synthetic sample instead"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    for split_name in args.split:
        if args.sample:
            src, name = SAMPLE_DIR / f"MINDsample_{split_name}", f"sample_{split_name}"
        else:
            src = mind_split_dir(split_name, args.size, RAW_DIR)
            name = src.name
        split = load_split(src, name)
        out = save_processed(split)
        print(f"{name}: {split.summary()} -> {out}")


if __name__ == "__main__":
    main()
