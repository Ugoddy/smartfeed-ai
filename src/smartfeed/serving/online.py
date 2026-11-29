"""Online feature computation: the same features as ``features/build.py``, one feed at a time.

Training computes features for millions of logged rows at once. The API has to compute them for
one request: a user, a handful of candidate articles and a time. Both use the same formulas and
the same saved state (article tables, embeddings, user histories, hourly click counts), and
``tests/test_serving.py`` replays logged impressions through this class to check that online and
offline features agree.

State that changes while the service runs:

* hourly impression/click counters per article, category and subcategory, updated by events
* first-seen time per article
* new articles, registered on first sight with their text and entities
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from smartfeed.features.build import (
    FEATURES,
    NS_PER_HOUR,
    PRIOR_CTR,
    PRIOR_WEIGHT,
    FeatureArtifacts,
    article_static_features,
)

STATIC_COLUMNS = [
    "category_code",
    "subcategory_code",
    "title_words",
    "abstract_words",
    "title_entities",
]


def _dot_rows(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Row-wise dot product computed exactly like training (einsum over matching rows)."""
    return np.einsum("ij,ij->i", mat, np.broadcast_to(vec, mat.shape)).astype("float32")


def smoothed_ctr(clicks: np.ndarray, imps: np.ndarray) -> np.ndarray:
    clicks = np.asarray(clicks, dtype="float32")
    imps = np.asarray(imps, dtype="float32")
    return ((clicks + PRIOR_CTR * PRIOR_WEIGHT) / (imps + PRIOR_WEIGHT)).astype("float32")


class HourlyCounter:
    """Impressions and clicks per (key, hour). Window queries exclude the current hour."""

    def __init__(self) -> None:
        self._data: dict[int, dict[int, list[int]]] = defaultdict(dict)

    def add(self, key: int, hour: int, imps: int = 1, clicks: int = 0) -> None:
        cell = self._data[key].get(hour)
        if cell is None:
            self._data[key][hour] = [imps, clicks]
        else:
            cell[0] += imps
            cell[1] += clicks

    def load(self, keys, hours, imps, clicks) -> None:
        for k, h, i, c in zip(keys, hours, imps, clicks, strict=True):
            self.add(int(k), int(h), int(i), int(c))

    def drop(self, key: int) -> None:
        self._data.pop(key, None)

    def drop_hours(self, lo: int, hi: int) -> None:
        """Remove all counts in hours lo..hi (inclusive) for every key."""
        for hours in self._data.values():
            for h in [h for h in hours if lo <= h <= hi]:
                del hours[h]

    def windows(self, key: int, hour: int) -> tuple[int, int, int, int, int, int]:
        """(imps_all, clicks_all, imps_24h, clicks_24h, imps_1h, clicks_1h) before ``hour``."""
        ia = ca = i24 = c24 = i1 = c1 = 0
        for h, (i, c) in self._data.get(key, {}).items():
            if h >= hour:
                continue
            ia += i
            ca += c
            if h >= hour - 24:
                i24 += i
                c24 += c
                if h == hour - 1:
                    i1 += i
                    c1 += c
        return ia, ca, i24, c24, i1, c1


@dataclass
class UserProfile:
    history_len: int
    cat_share: np.ndarray
    sub_share: np.ndarray
    text_vec: np.ndarray
    entity_set: set
    entity_vec: np.ndarray
    history: set


class OnlineFeatures:
    """Feature builder plus the live state it needs."""

    def __init__(self, art: FeatureArtifacts, warm: bool = True, max_live: int = 20_000) -> None:
        if art.news_ids is None:
            raise ValueError("artifacts have no serving state; rebuild features (Phase 3+)")
        self.art = art
        self.ids = list(art.news_ids)
        self.news_pos = {nid: i for i, nid in enumerate(self.ids)}
        self.user_pos = {uid: i for i, uid in enumerate(art.user_ids)}
        self.static = art.static[STATIC_COLUMNS + ["history_pop"]].to_numpy("float32")
        self.cat_codes = art.static["category_code"].to_numpy("int64")
        self.sub_codes = art.static["subcategory_code"].to_numpy("int64")
        self.text_emb = art.text_emb
        self.entity_lists = list(art.entity_lists)
        self.entity_vec = art.entity_vec
        self.n_cat = len(art.categories)
        self.n_sub = len(art.subcategories)
        self.meta = art.news_meta.set_index("news_id") if art.news_meta is not None else None
        self.news_counter = HourlyCounter()
        self.cat_counter = HourlyCounter()
        self.sub_counter = HourlyCounter()
        self.first_seen = np.full(len(self.news_pos), -1, dtype="int64")
        self.clock_ns: int | None = None
        self.n = len(self.ids)  # rows in use (arrays may have spare capacity)
        self.max_live = max_live
        self.live_slots: deque[int] = deque()
        self.extra_meta: dict[str, dict] = {}
        if warm:
            self._warm_start()

    # ------------------------------------------------------------------ state
    def _warm_start(self) -> None:
        h = self.art.hourly
        self.news_counter.load(h["news_idx"], h["hb"], h["imps"], h["clicks"])
        for name, counter in (("cat", self.cat_counter), ("subcat", self.sub_counter)):
            t = self.art.topic_hourly[name]
            counter.load(t["code"], t["hb"], t["imps"], t["clicks"])
        self.first_seen[: len(self.art.first_seen_ns)] = self.art.first_seen_ns
        if len(h):
            self.clock_ns = int((h["hb"].max() + 1) * NS_PER_HOUR - 1)

    def ingest(self, news_ids, times_ns, clicked) -> tuple[int, int]:
        """Record shown/clicked outcomes. Returns (ingested, unknown articles)."""
        ok = unknown = 0
        for nid, t, c in zip(news_ids, times_ns, clicked, strict=True):
            i = self.news_pos.get(nid)
            if i is None:
                unknown += 1
                continue
            t = int(t)
            hour = t // NS_PER_HOUR
            c = int(bool(c))
            self.news_counter.add(i, hour, 1, c)
            self.cat_counter.add(int(self.cat_codes[i]), hour, 1, c)
            self.sub_counter.add(int(self.sub_codes[i]), hour, 1, c)
            if self.first_seen[i] < 0 or t < self.first_seen[i]:
                self.first_seen[i] = t
            self.clock_ns = t if self.clock_ns is None else max(self.clock_ns, t)
            ok += 1
        return ok, unknown

    def _grow(self, need: int) -> None:
        """Make room for ``need`` rows, growing arrays in chunks (amortised O(1) per article)."""
        cap = len(self.static)
        if need <= cap:
            return
        new_cap = max(need, int(cap * 1.25) + 1024)

        def grow(a: np.ndarray, fill=0):
            out = np.full((new_cap, *a.shape[1:]), fill, dtype=a.dtype)
            out[: len(a)] = a
            return out

        self.static = grow(self.static)
        self.cat_codes = grow(self.cat_codes, -1)
        self.sub_codes = grow(self.sub_codes, -1)
        self.text_emb = grow(self.text_emb)
        self.entity_vec = grow(self.entity_vec)
        self.first_seen = grow(self.first_seen, -1)

    def register_article(
        self,
        news_id: str,
        title: str,
        abstract: str = "",
        category: str = "",
        subcategory: str = "",
        entities: list[str] | None = None,
        live: bool = False,
        first_seen_ns: int | None = None,
    ) -> int:
        """Add a new article (for example a live headline or post) so it can be ranked.

        ``live=True`` articles live in a recycled pool of ``max_live`` slots: when the pool is
        full the oldest live article is forgotten, so a long-running stream uses bounded memory.
        """
        if news_id in self.news_pos:
            return self.news_pos[news_id]
        art = self.art
        entities = list(dict.fromkeys(entities or []))
        row = pd.DataFrame(
            {
                "news_id": [news_id],
                "category": [category],
                "subcategory": [subcategory],
                "title": [title],
                "abstract": [abstract],
                "title_entities": ['"Label"' * len(entities)],
                "abstract_entities": [""],
            }
        )
        static = article_static_features(row, art.categories, art.subcategories)
        static_row = np.append(static[STATIC_COLUMNS].to_numpy("float32")[0], 0.0)  # pop = 0
        text = (title + " " + abstract).lower()
        emb = normalize(art.svd.transform(art.vectorizer.transform([text]))).astype("float32")
        ent = np.zeros(self.entity_vec.shape[1], dtype="float32")
        if art.entity_vectors is not None and entities:
            ids, vecs = art.entity_vectors
            pos = ids.get_indexer(entities)
            if (pos >= 0).any():
                ent = normalize(vecs[pos[pos >= 0]].sum(axis=0, keepdims=True))[0]

        if live and len(self.live_slots) >= self.max_live:
            i = self.live_slots.popleft()  # recycle the oldest live slot
            old = self.ids[i]
            self.news_pos.pop(old, None)
            self.extra_meta.pop(old, None)
            self.news_counter.drop(i)
        else:
            i = self.n
            self._grow(i + 1)
            self.ids.append(news_id)
            self.entity_lists.append([])
            self.n += 1
        if live:
            self.live_slots.append(i)
        self.ids[i] = news_id
        self.news_pos[news_id] = i
        self.static[i] = static_row
        self.cat_codes[i] = int(static_row[0])
        self.sub_codes[i] = int(static_row[1])
        self.text_emb[i] = emb[0, : self.text_emb.shape[1]]
        self.entity_vec[i] = ent[: self.entity_vec.shape[1]]
        self.entity_lists[i] = entities
        self.first_seen[i] = -1 if first_seen_ns is None else int(first_seen_ns)
        self.extra_meta[news_id] = {
            "category": category,
            "subcategory": subcategory,
            "title": title,
            "abstract": abstract,
        }
        return i

    def meta_for(self, news_id: str) -> dict | None:
        if news_id in self.extra_meta:
            return self.extra_meta[news_id]
        if self.meta is not None and news_id in self.meta.index:
            return self.meta.loc[news_id].to_dict()
        return None

    def rewind(self, start_ns: int, end_ns: int) -> None:
        """Forget logged activity in [start, end] so it can be replayed event by event."""
        lo, hi = start_ns // NS_PER_HOUR, end_ns // NS_PER_HOUR
        for counter in (self.news_counter, self.cat_counter, self.sub_counter):
            counter.drop_hours(lo, hi)
        base = len(self.art.news_ids)
        fs = self.first_seen[:base]
        fs[(fs >= start_ns) & (fs <= end_ns)] = -1
        self.clock_ns = start_ns

    # --------------------------------------------------------------- features
    def user_profile(self, user_id: str | None = None, history: list[str] | None = None):
        if history is None and user_id is not None and user_id in self.user_pos:
            history = self.art.user_histories[self.user_pos[user_id]]
        idx = sorted({self.news_pos[h] for h in (history or []) if h in self.news_pos})
        n = len(idx)
        if n == 0:
            z = np.zeros(1, dtype="float32")
            return UserProfile(
                0,
                np.zeros(self.n_cat, "float32"),
                np.zeros(self.n_sub, "float32"),
                np.zeros(self.text_emb.shape[1], "float32"),
                set(),
                z,
                set(),
            )
        idx = np.asarray(idx)
        # same sparse path as training (normalize(normalize(hist, l1) @ emb)) for exact ties
        row = normalize(
            sparse.csr_matrix(
                (np.ones(n, dtype="float32"), (np.zeros(n, dtype="int64"), idx)),
                shape=(1, self.n),
            ),
            norm="l1",
        )
        cats, subs = self.cat_codes[idx], self.sub_codes[idx]
        cat_share = (np.bincount(cats[cats >= 0], minlength=self.n_cat) / n).astype("float32")
        sub_share = (np.bincount(subs[subs >= 0], minlength=self.n_sub) / n).astype("float32")
        text = normalize(row @ self.text_emb[: self.n])[0].astype("float32")
        ents = {e for i in idx for e in self.entity_lists[i]}
        ent_vec = normalize(row @ self.entity_vec[: self.n])[0].astype("float32")
        return UserProfile(n, cat_share, sub_share, text, ents, ent_vec, {self.ids[i] for i in idx})

    def features(self, profile: UserProfile, candidates: list[str], time_ns: int) -> pd.DataFrame:
        """Feature rows for ``candidates`` shown to a user at ``time_ns`` (FEATURES order)."""
        pos = np.array([self.news_pos[c] for c in candidates], dtype="int64")
        hour = int(time_ns) // NS_PER_HOUR
        st = self.static[pos]
        f: dict[str, np.ndarray] = {
            "category_code": st[:, 0].astype("int16"),
            "subcategory_code": st[:, 1].astype("int16"),
            "title_words": st[:, 2],
            "abstract_words": st[:, 3],
            "title_entities": st[:, 4],
        }
        win = np.array(
            [self.news_counter.windows(int(i), hour) for i in pos], dtype="float32"
        ).reshape(-1, 6)
        f["imps_all"], f["clicks_all"] = win[:, 0], win[:, 1]
        f["ctr_all"] = smoothed_ctr(win[:, 1], win[:, 0])
        f["imps_24h"], f["clicks_24h"] = win[:, 2], win[:, 3]
        f["ctr_24h"] = smoothed_ctr(win[:, 3], win[:, 2])
        f["imps_1h"], f["clicks_1h"] = win[:, 4], win[:, 5]

        first = self.first_seen[pos].copy()
        first = np.where((first < 0) | (first > time_ns), time_ns, first)
        f["age_hours"] = ((int(time_ns) - first) / NS_PER_HOUR).astype("float32")
        f["history_pop"] = st[:, 5]

        n = profile.history_len
        f["history_len"] = np.full(len(pos), n, dtype="float32")
        f["user_n_categories"] = np.full(len(pos), (profile.cat_share > 0).sum(), "float32")
        cat = self.cat_codes[pos]
        sub = self.sub_codes[pos]
        f["cat_affinity"] = np.where(cat >= 0, profile.cat_share[np.clip(cat, 0, None)], 0)
        f["subcat_affinity"] = np.where(sub >= 0, profile.sub_share[np.clip(sub, 0, None)], 0)
        f["cat_affinity"] = f["cat_affinity"].astype("float32")
        f["subcat_affinity"] = f["subcat_affinity"].astype("float32")
        sim = _dot_rows(self.text_emb[pos], profile.text_vec)
        f["title_sim"] = sim if n > 0 else np.full(len(pos), np.nan, dtype="float32")
        f["in_history"] = np.array([c in profile.history for c in candidates], dtype="float32")

        f["hour"] = np.full(len(pos), (int(time_ns) // NS_PER_HOUR) % 24, dtype="float32")
        f["n_candidates"] = np.full(len(pos), len(pos), dtype="float32")

        cat_w = np.array(
            [self.cat_counter.windows(int(c), hour) for c in cat], dtype="float32"
        ).reshape(-1, 6)
        sub_w = np.array(
            [self.sub_counter.windows(int(s), hour) for s in sub], dtype="float32"
        ).reshape(-1, 6)
        f["cat_ctr_24h"] = smoothed_ctr(cat_w[:, 3], cat_w[:, 2])
        f["subcat_ctr_24h"] = smoothed_ctr(sub_w[:, 3], sub_w[:, 2])
        f["subcat_imps_24h"] = sub_w[:, 2]

        counts = np.array([len(self.entity_lists[i]) for i in pos], dtype="int64")
        hits = np.array(
            [sum(e in profile.entity_set for e in self.entity_lists[i]) for i in pos],
            dtype="float64",
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            f["entity_overlap"] = np.where(counts > 0, hits / counts, np.nan).astype("float32")
        f["n_entities"] = counts.astype("float32")
        ev = self.entity_vec[pos]
        has = np.linalg.norm(ev, axis=1) > 0
        user_has = (
            profile.entity_vec.shape[0] == ev.shape[1] and np.linalg.norm(profile.entity_vec) > 0
        )
        if user_has:
            esim = _dot_rows(ev, profile.entity_vec)
            esim[~has] = np.nan
        else:
            esim = np.full(len(pos), np.nan, dtype="float32")
        f["entity_sim"] = esim

        df = pd.DataFrame(f)
        df["rank_clicks_24h"] = df["clicks_24h"].rank(pct=True).astype("float32")
        df["rank_age"] = df["age_hours"].rank(pct=True).astype("float32")
        df["rank_title_sim"] = df["title_sim"].rank(pct=True).astype("float32")
        df["rank_ctr_24h"] = df["ctr_24h"].rank(pct=True).astype("float32")
        df["category_code"] = df["category_code"].astype("int16")
        df["subcategory_code"] = df["subcategory_code"].astype("int16")
        return df[FEATURES]
