"""Leak-free features for ranking candidate articles within an impression.

Every feature for a candidate shown at time t uses only information available before t:

* **Article content** (static): category, subcategory, title/abstract length, entity count,
  and a 64-d text embedding (TF-IDF + SVD over title and abstract).
* **Popularity** (time-aware): impressions and clicks the article received in *earlier hours*
  only (all-time-so-far, last 24 h, last hour), with CTR smoothed toward the global mean.
  The current hour is never counted, so a candidate's own click cannot leak into its features.
* **Freshness**: hours since the article first appeared in any feed.
* **User** (static): click-history length and topic diversity. In MIND the history comes from
  the four weeks before the logged impressions, so it is fixed and contains no future clicks.
* **User x article**: share of the user's history in the candidate's category and subcategory,
  cosine similarity between the candidate's text and the user's history, already-read flag.
* **Trending topics** (Phase 3): smoothed CTR of the candidate's category and subcategory over
  the previous 24 h (earlier hours only). Useful for everyone, and the main signal for
  cold-start users who have no history.
* **Entities** (Phase 3): MIND links titles and abstracts to Wikidata entities and ships
  pretrained 100-d knowledge-graph (TransE) embeddings for them. Features: how many entities the
  candidate has, the share of them the user has read about before, and cosine similarity between
  the candidate's entities and the user's history entities.
* **Within-impression ranks** of popularity, CTR, freshness and similarity, so the model can
  compare candidates shown side by side.

Deliberately excluded: ``list_pos``. The logged order reflects Microsoft's production ranker,
so using it would copy that ranker instead of learning from the content.

Usage:
    python -m smartfeed.features.build            # MIND-small train + dev
    python -m smartfeed.features.build --sample   # synthetic sample
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from smartfeed.config import FEATURES_DIR, MODELS_DIR, RAW_DIR
from smartfeed.data.mind import MindSplit, load_processed

log = logging.getLogger(__name__)

DEV_QID_OFFSET = 10_000_000  # train and dev impression IDs both start at 1
PRIOR_CTR = 0.04  # MIND-small overall CTR; rarely shown articles are shrunk toward it
PRIOR_WEIGHT = 50.0  # pseudo-impressions behind the prior
EMBED_DIM = 64
NS_PER_HOUR = 3_600 * 10**9

ID_COLUMNS = ["split", "qid", "impression_id", "user_id", "news_id", "time", "clicked"]
CATEGORICAL = ["category_code", "subcategory_code"]
PHASE2_FEATURES = [
    # article content
    "category_code",
    "subcategory_code",
    "title_words",
    "abstract_words",
    "title_entities",
    # popularity and freshness (earlier hours only)
    "imps_all",
    "clicks_all",
    "ctr_all",
    "imps_24h",
    "clicks_24h",
    "ctr_24h",
    "imps_1h",
    "clicks_1h",
    "age_hours",
    "history_pop",
    # user
    "history_len",
    "user_n_categories",
    # user x article
    "cat_affinity",
    "subcat_affinity",
    "title_sim",
    "in_history",
    # context
    "hour",
    "n_candidates",
    # within-impression ranks
    "rank_clicks_24h",
    "rank_age",
    "rank_title_sim",
]
PHASE3_NEW_FEATURES = [
    "cat_ctr_24h",
    "subcat_ctr_24h",
    "subcat_imps_24h",
    "n_entities",
    "entity_overlap",
    "entity_sim",
    "rank_ctr_24h",
]
FEATURES = PHASE2_FEATURES + PHASE3_NEW_FEATURES
# Phase 3 feature groups, tested one at a time on two validation days (see models/ranker.py)
FEATURE_GROUPS = {
    "trending topics": ["cat_ctr_24h", "subcat_ctr_24h", "subcat_imps_24h", "rank_ctr_24h"],
    "entities": ["n_entities", "entity_overlap", "entity_sim"],
}


@dataclass
class FeatureArtifacts:
    """Everything needed to compute the same features at serving time (Phase 4).

    The serving code rebuilds features from exactly these arrays, so online and offline
    features match (checked by ``tests/test_serving.py``).
    """

    categories: list[str]
    subcategories: list[str]
    vectorizer: TfidfVectorizer
    svd: TruncatedSVD
    feature_names: list[str] = field(default_factory=lambda: list(FEATURES))
    prior_ctr: float = PRIOR_CTR
    prior_weight: float = PRIOR_WEIGHT
    # article catalogue (row i = news_ids[i])
    news_ids: list[str] | None = None
    news_meta: pd.DataFrame | None = None  # news_id, category, subcategory, title, abstract
    static: pd.DataFrame | None = None  # article_static_features + history_pop
    text_emb: np.ndarray | None = None  # L2-normalised text embeddings
    entity_lists: list[list[str]] | None = None
    entity_vec: np.ndarray | None = None  # L2-normalised entity embedding, zeros if none
    entity_vectors: tuple[pd.Index, np.ndarray] | None = None  # for new articles
    # users
    user_ids: list[str] | None = None
    user_histories: list[list[str]] | None = None
    # popularity state at the end of the logs: hourly counts and first-seen times
    hourly: pd.DataFrame | None = None  # news_idx, hb, imps, clicks
    topic_hourly: dict | None = None  # "cat"/"subcat" -> DataFrame(code, hb, imps, clicks)
    first_seen_ns: np.ndarray | None = None  # per article, -1 if never shown


# --------------------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------------------


def article_static_features(
    news: pd.DataFrame, categories: list[str], subcategories: list[str]
) -> pd.DataFrame:
    """Content features that do not change over time. Row order matches ``news``."""
    title = news["title"].fillna("")
    abstract = news["abstract"].fillna("")
    return pd.DataFrame(
        {
            "category_code": pd.Categorical(
                news["category"].astype(str), categories=categories
            ).codes.astype("int16"),
            "subcategory_code": pd.Categorical(
                news["subcategory"].astype(str), categories=subcategories
            ).codes.astype("int16"),
            "title_words": title.str.split().str.len().fillna(0).astype("float32"),
            "abstract_words": abstract.str.split().str.len().fillna(0).astype("float32"),
            "title_entities": news["title_entities"]
            .fillna("")
            .str.count('"Label"')
            .astype("float32"),
        }
    )


def _smoothed_ctr(clicks: np.ndarray, imps: np.ndarray) -> np.ndarray:
    return ((clicks + PRIOR_CTR * PRIOR_WEIGHT) / (imps + PRIOR_WEIGHT)).astype("float32")


def windowed_counts(key: np.ndarray, hour_bucket: np.ndarray, clicked: np.ndarray):
    """Impressions and clicks per (key, hour) using only hours strictly before the current one.

    ``key`` is any integer id (article, category, subcategory). Returns a frame keyed by
    (news_idx, hb), where ``news_idx`` holds the key, with all-time, 24 h and 1 h windows.
    """
    rows = pd.DataFrame({"news_idx": key, "hb": hour_bucket, "clicked": clicked})
    agg = (
        rows.groupby(["news_idx", "hb"], sort=True)["clicked"]
        .agg(imps="size", clicks="sum")
        .reset_index()
    )
    grp = agg.groupby("news_idx", sort=False)
    agg["cum_imps"] = grp["imps"].cumsum()
    agg["cum_clicks"] = grp["clicks"].cumsum()

    right = agg[["news_idx", "hb", "cum_imps", "cum_clicks"]].sort_values("hb")

    def cumulative_at(lag_hours: int) -> tuple[np.ndarray, np.ndarray]:
        """Cumulative impressions/clicks up to and including hour (hb - lag_hours)."""
        left = pd.DataFrame(
            {
                "news_idx": agg["news_idx"].values,
                "key": agg["hb"].values - lag_hours,
                "pos": np.arange(len(agg)),
            }
        ).sort_values("key")
        m = pd.merge_asof(
            left, right, left_on="key", right_on="hb", by="news_idx", direction="backward"
        ).sort_values("pos")
        return (
            m["cum_imps"].fillna(0).to_numpy("float32"),
            m["cum_clicks"].fillna(0).to_numpy("float32"),
        )

    imps_all, clicks_all = cumulative_at(1)  # everything before the current hour
    imps_25, clicks_25 = cumulative_at(25)
    imps_2, clicks_2 = cumulative_at(2)

    out = agg[["news_idx", "hb"]].copy()
    out["imps_all"] = imps_all
    out["clicks_all"] = clicks_all
    out["ctr_all"] = _smoothed_ctr(clicks_all, imps_all)
    out["imps_24h"] = imps_all - imps_25
    out["clicks_24h"] = clicks_all - clicks_25
    out["ctr_24h"] = _smoothed_ctr(out["clicks_24h"].values, out["imps_24h"].values)
    out["imps_1h"] = imps_all - imps_2
    out["clicks_1h"] = clicks_all - clicks_2
    return out


popularity_features = windowed_counts  # per-article popularity (Phase 2 name)


def parse_entity_ids(news: pd.DataFrame) -> list[list[str]]:
    """Unique Wikidata ids mentioned in each article's title and abstract entities."""
    pattern = r'"WikidataId":\s*"(Q\d+)"'
    both = news["title_entities"].fillna("") + " " + news["abstract_entities"].fillna("")
    return [list(dict.fromkeys(ids)) for ids in both.str.findall(pattern)]


def load_entity_vectors(paths) -> tuple[pd.Index, np.ndarray] | None:
    """Read MIND ``entity_embedding.vec`` files (id + 100 floats, tab separated)."""
    frames = []
    for path in paths:
        df = pd.read_csv(path, sep="\t", header=None, quoting=3, engine="c")
        df = df.dropna(axis=1, how="all")
        frames.append(df)
    if not frames:
        return None
    vec = pd.concat(frames, ignore_index=True).drop_duplicates(0).reset_index(drop=True)
    return pd.Index(vec[0].astype(str)), normalize(vec.iloc[:, 1:].to_numpy("float32"))


def find_entity_vector_files(root) -> list:
    """Entity embedding files under the raw MIND folders (they may sit one level down)."""
    from pathlib import Path

    return sorted(Path(root).rglob("entity_embedding.vec"))


def text_embeddings(news: pd.DataFrame, seed: int = 0):
    """L2-normalised 64-d embeddings of title + abstract (TF-IDF then truncated SVD)."""
    text = (news["title"].fillna("") + " " + news["abstract"].fillna("")).str.lower()
    vectorizer = TfidfVectorizer(
        stop_words="english",
        min_df=2 if len(news) >= 100 else 1,
        max_features=50_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        dtype=np.float32,
    )
    tfidf = vectorizer.fit_transform(text)
    dim = max(1, min(EMBED_DIM, tfidf.shape[1] - 1, tfidf.shape[0] - 1))
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    emb = normalize(svd.fit_transform(tfidf)).astype("float32")
    return emb, vectorizer, svd


def user_history_matrix(histories: pd.Series, news_index: pd.Index) -> sparse.csr_matrix:
    """Binary users x articles matrix of past clicks (row order = ``histories``)."""
    lengths = histories.str.len().fillna(0).astype(int).to_numpy()
    flat = np.concatenate([np.asarray(h, dtype=object) for h in histories if len(h)] or [[]])
    cols = news_index.get_indexer(flat)
    rows = np.repeat(np.arange(len(histories)), lengths)
    keep = cols >= 0
    data = np.ones(int(keep.sum()), dtype="float32")
    mat = sparse.csr_matrix(
        (data, (rows[keep], cols[keep])), shape=(len(histories), len(news_index))
    )
    mat.data[:] = 1.0  # duplicates in a history count once
    return mat


def _rowwise_dot(
    a: np.ndarray, b: np.ndarray, ia: np.ndarray, ib: np.ndarray, chunk: int = 1_000_000
) -> np.ndarray:
    out = np.empty(len(ia), dtype="float32")
    for s in range(0, len(ia), chunk):
        out[s : s + chunk] = np.einsum("ij,ij->i", a[ia[s : s + chunk]], b[ib[s : s + chunk]])
    return out


# --------------------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------------------


def build_features(
    train: MindSplit,
    dev: MindSplit,
    entity_vectors: tuple[pd.Index, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, FeatureArtifacts]:
    """Feature table for train and dev candidates (one row per impression x candidate)."""
    t0 = time.time()
    news = (
        pd.concat([train.news, dev.news], ignore_index=True)
        .drop_duplicates("news_id")
        .reset_index(drop=True)
    )
    news_index = pd.Index(news["news_id"].astype(str))
    categories = sorted(news["category"].astype(str).unique())
    subcategories = sorted(news["subcategory"].astype(str).unique())

    inter = pd.concat(
        [train.interactions.assign(split="train"), dev.interactions.assign(split="dev")],
        ignore_index=True,
    )
    inter["split"] = inter["split"].astype("category")
    inter["qid"] = inter["impression_id"].astype("int64") + np.where(
        inter["split"].eq("dev"), DEV_QID_OFFSET, 0
    )
    inter["clicked"] = inter["clicked"].fillna(0).astype("int8")
    news_idx = news_index.get_indexer(inter["news_id"].astype(str))
    if (news_idx < 0).any():
        raise ValueError("some candidates are missing from news.tsv")
    log.info("combined %s candidate rows (%.0fs)", f"{len(inter):,}", time.time() - t0)

    # article content
    static = article_static_features(news, categories, subcategories)
    feats = static.iloc[news_idx].reset_index(drop=True)

    # popularity, earlier hours only
    inter["time"] = inter["time"].astype("datetime64[ns]")  # unit varies with pandas version
    hb = inter["time"].astype("int64").to_numpy() // NS_PER_HOUR
    pop = popularity_features(news_idx, hb, inter["clicked"].to_numpy())
    key = pd.DataFrame({"news_idx": news_idx, "hb": hb})
    pop_rows = key.merge(pop, on=["news_idx", "hb"], how="left")
    for col in [
        "imps_all",
        "clicks_all",
        "ctr_all",
        "imps_24h",
        "clicks_24h",
        "ctr_24h",
        "imps_1h",
        "clicks_1h",
    ]:
        feats[col] = pop_rows[col].to_numpy("float32")

    clicked = inter["clicked"].to_numpy()
    for name, codes in (
        ("cat", static["category_code"].to_numpy()),
        ("subcat", static["subcategory_code"].to_numpy()),
    ):
        topic = codes[news_idx].astype("int64")
        trend = windowed_counts(topic, hb, clicked)
        trend_rows = pd.DataFrame({"news_idx": topic, "hb": hb}).merge(
            trend, on=["news_idx", "hb"], how="left"
        )
        feats[f"{name}_ctr_24h"] = trend_rows["ctr_24h"].to_numpy("float32")
        if name == "subcat":
            feats["subcat_imps_24h"] = trend_rows["imps_24h"].to_numpy("float32")

    first_seen = inter.groupby(news_idx)["time"].min()
    feats["age_hours"] = (
        (inter["time"].to_numpy() - first_seen.reindex(news_idx).to_numpy())
        / np.timedelta64(1, "h")
    ).astype("float32")
    log.info("popularity done (%.0fs)", time.time() - t0)

    # users (history is fixed per user in MIND)
    users = (
        pd.concat([train.behaviors, dev.behaviors], ignore_index=True)
        .drop_duplicates("user_id")[["user_id", "history"]]
        .reset_index(drop=True)
    )
    users["history"] = users["history"].apply(lambda h: list(h) if h is not None else [])
    user_index = pd.Index(users["user_id"].astype(str))
    user_idx = user_index.get_indexer(inter["user_id"].astype(str))
    hist = user_history_matrix(users["history"], news_index)

    history_pop = np.asarray(hist.sum(axis=0)).ravel()
    feats["history_pop"] = np.log1p(history_pop[news_idx]).astype("float32")
    feats["history_len"] = np.asarray(hist.sum(axis=1)).ravel()[user_idx].astype("float32")

    cat_codes = static["category_code"].to_numpy()
    sub_codes = static["subcategory_code"].to_numpy()
    cat_onehot = sparse.csr_matrix(
        (np.ones(len(news), dtype="float32"), (np.arange(len(news)), cat_codes)),
        shape=(len(news), len(categories)),
    )
    sub_onehot = sparse.csr_matrix(
        (np.ones(len(news), dtype="float32"), (np.arange(len(news)), sub_codes)),
        shape=(len(news), len(subcategories)),
    )
    user_cat = normalize(hist @ cat_onehot, norm="l1").toarray().astype("float32")
    user_sub = normalize(hist @ sub_onehot, norm="l1").toarray().astype("float32")
    feats["user_n_categories"] = (user_cat > 0).sum(axis=1)[user_idx].astype("float32")
    feats["cat_affinity"] = user_cat[user_idx, cat_codes[news_idx]]
    feats["subcat_affinity"] = user_sub[user_idx, sub_codes[news_idx]]

    hist_keys = np.unique(hist.tocoo().row.astype("int64") * len(news_index) + hist.tocoo().col)
    row_keys = user_idx.astype("int64") * len(news_index) + news_idx
    feats["in_history"] = np.isin(row_keys, hist_keys).astype("float32")
    log.info("user features done (%.0fs)", time.time() - t0)

    # text similarity between candidate and the user's history
    emb, vectorizer, svd = text_embeddings(news)
    user_emb = normalize(normalize(hist, norm="l1") @ emb).astype("float32")
    sim = _rowwise_dot(emb, user_emb, news_idx, user_idx)
    sim[feats["history_len"].to_numpy() == 0] = np.nan
    feats["title_sim"] = sim
    log.info("text similarity done (%.0fs)", time.time() - t0)

    # entities: overlap with the user's history and knowledge-graph similarity
    ent_lists = parse_entity_ids(news)
    ent_index = pd.Index(sorted({e for ids in ent_lists for e in ids}))
    n_ent = np.array([len(ids) for ids in ent_lists], dtype="int64")
    ent_cols = ent_index.get_indexer([e for ids in ent_lists for e in ids])
    news_ent = sparse.csr_matrix(
        (
            np.ones(len(ent_cols), dtype="float32"),
            (np.repeat(np.arange(len(news)), n_ent), ent_cols),
        ),
        shape=(len(news), max(len(ent_index), 1)),
    )
    feats["n_entities"] = n_ent[news_idx].astype("float32")
    user_ent = (hist @ news_ent).tocoo()
    user_ent_keys = np.unique(user_ent.row.astype("int64") * news_ent.shape[1] + user_ent.col)
    # every (row, entity) pair of every candidate, checked against the user's history entities
    row_ptr = news_ent.indptr
    counts = n_ent[news_idx]
    pair_row = np.repeat(np.arange(len(news_idx)), counts)
    starts = np.repeat(row_ptr[news_idx], counts)
    offsets = np.arange(len(pair_row)) - np.repeat(np.cumsum(counts) - counts, counts)
    pair_ent = news_ent.indices[starts + offsets]
    seen = np.isin(user_idx[pair_row].astype("int64") * news_ent.shape[1] + pair_ent, user_ent_keys)
    hits = np.bincount(pair_row, weights=seen, minlength=len(news_idx))
    with np.errstate(invalid="ignore", divide="ignore"):
        feats["entity_overlap"] = np.where(counts > 0, hits / counts, np.nan).astype("float32")

    ent_sim = np.full(len(news_idx), np.nan, dtype="float32")
    news_vec = np.zeros((len(news), 1), dtype="float32")
    if entity_vectors is not None:
        vec_ids, vec = entity_vectors
        lookup = vec_ids.get_indexer(ent_index)
        mapped = np.zeros((len(ent_index), vec.shape[1]), dtype="float32")
        mapped[lookup >= 0] = vec[lookup[lookup >= 0]]
        news_vec = normalize(news_ent @ mapped).astype("float32")
        has_vec = np.linalg.norm(news_vec, axis=1) > 0
        user_vec = normalize(normalize(hist, norm="l1") @ news_vec).astype("float32")
        user_has = np.linalg.norm(user_vec, axis=1) > 0
        ent_sim = _rowwise_dot(news_vec, user_vec, news_idx, user_idx)
        ent_sim[~(has_vec[news_idx] & user_has[user_idx])] = np.nan
    feats["entity_sim"] = ent_sim
    log.info("entity features done (%.0fs)", time.time() - t0)

    # context and within-impression ranks
    feats["hour"] = inter["time"].dt.hour.astype("float32")
    feats["n_candidates"] = inter["n_candidates"].astype("float32")
    feats["qid"] = inter["qid"].to_numpy()
    grp = feats.groupby("qid", sort=False)
    feats["rank_clicks_24h"] = grp["clicks_24h"].rank(pct=True).astype("float32")
    feats["rank_age"] = grp["age_hours"].rank(pct=True).astype("float32")
    feats["rank_title_sim"] = grp["title_sim"].rank(pct=True).astype("float32")
    feats["rank_ctr_24h"] = grp["ctr_24h"].rank(pct=True).astype("float32")
    feats = feats.drop(columns="qid")

    out = pd.concat([inter[ID_COLUMNS].reset_index(drop=True), feats[FEATURES]], axis=1)
    log.info("feature table %s x %d (%.0fs)", f"{len(out):,}", len(FEATURES), time.time() - t0)
    hourly = (
        pd.DataFrame({"news_idx": news_idx, "hb": hb, "clicked": clicked})
        .groupby(["news_idx", "hb"])["clicked"]
        .agg(imps="size", clicks="sum")
        .reset_index()
    )
    topic_hourly = {
        name: pd.DataFrame(
            {
                "code": codes[hourly["news_idx"]],
                "hb": hourly["hb"],
                "imps": hourly["imps"],
                "clicks": hourly["clicks"],
            }
        )
        .groupby(["code", "hb"])[["imps", "clicks"]]
        .sum()
        .reset_index()
        for name, codes in (("cat", cat_codes), ("subcat", sub_codes))
    }
    first_ns = np.full(len(news), -1, dtype="int64")
    first_ns[first_seen.index.to_numpy()] = first_seen.astype("datetime64[ns]").astype("int64")
    artifacts = FeatureArtifacts(
        categories,
        subcategories,
        vectorizer,
        svd,
        news_ids=list(news_index),
        news_meta=news[["news_id", "category", "subcategory", "title", "abstract"]]
        .astype(str)
        .reset_index(drop=True),
        static=static.assign(history_pop=np.log1p(history_pop).astype("float32")),
        text_emb=emb,
        entity_lists=ent_lists,
        entity_vec=news_vec,
        entity_vectors=entity_vectors,
        user_ids=list(user_index),
        user_histories=users["history"].tolist(),
        hourly=hourly,
        topic_hourly=topic_hourly,
        first_seen_ns=first_ns,
    )
    return out, artifacts


def save_features(table: pd.DataFrame, artifacts: FeatureArtifacts, name: str = "mind_small"):
    target = FEATURES_DIR / name
    target.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        part = table[table["split"] == split].drop(columns="split")
        part.to_parquet(target / f"{split}.parquet", index=False)
    (target / "features.json").write_text(
        json.dumps({"features": FEATURES, "categorical": CATEGORICAL}, indent=2)
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, MODELS_DIR / f"feature_artifacts_{name}.joblib")
    return target


def load_features(name: str = "mind_small") -> tuple[pd.DataFrame, pd.DataFrame]:
    src = FEATURES_DIR / name
    return pd.read_parquet(src / "train.parquet"), pd.read_parquet(src / "dev.parquet")


def main(argv: list[str] | None = None) -> None:
    # Run through the importable module, not __main__, so the saved artifacts can be loaded
    # anywhere (pickle records the module path of FeatureArtifacts).
    from smartfeed.features import build as module

    module._main(argv)


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build ranking features")
    parser.add_argument("--sample", action="store_true", help="use the synthetic sample")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    vectors = None
    if args.sample:
        train, dev, name = load_processed("sample_train"), load_processed("sample_dev"), "sample"
    else:
        train = load_processed("MINDsmall_train")
        dev = load_processed("MINDsmall_dev")
        name = "mind_small"
        files = find_entity_vector_files(RAW_DIR)
        vectors = load_entity_vectors(files)
        log.info(
            "entity vectors: %d files, %s ids",
            len(files),
            "no" if vectors is None else f"{len(vectors[0]):,}",
        )
    table, artifacts = build_features(train, dev, vectors)
    print(f"features written to {save_features(table, artifacts, name)}")


if __name__ == "__main__":
    main()
