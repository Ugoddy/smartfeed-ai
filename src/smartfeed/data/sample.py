"""Generate a small synthetic dataset in the exact MIND file format.

Why: tests and CI should not depend on downloading a 100 MB dataset, and the
notebooks should still run (with a clear warning) before the real data is in place.
The generator builds in a few realistic patterns (topic preferences, popular
articles, freshness, cold-start users) so the EDA has something to find. It is
not a substitute for MIND, and no reported result should come from it.

Usage:
    python -m smartfeed.data.sample            # writes data/sample/MINDsample_{train,dev}
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from smartfeed.config import SAMPLE_DIR

CATEGORIES = {
    # category: (catalogue weight, subcategories)
    "news": (0.28, ["newsus", "newsworld", "newspolitics", "newscrime"]),
    "sports": (0.22, ["football_nfl", "basketball_nba", "soccer", "golf"]),
    "finance": (0.08, ["markets", "personalfinance", "companies"]),
    "lifestyle": (0.08, ["lifestyleroyals", "shop-holidays", "relationships"]),
    "health": (0.05, ["wellness", "medical", "fitness"]),
    "foodanddrink": (0.05, ["recipes", "restaurants"]),
    "travel": (0.04, ["travelnews", "traveltrip"]),
    "weather": (0.04, ["weathertopstories"]),
    "autos": (0.04, ["autosnews", "autosreview"]),
    "video": (0.04, ["viral", "animals"]),
    "tv": (0.03, ["tvnews", "tv-celebrity"]),
    "movies": (0.03, ["movienews", "movies-celebrity"]),
    "music": (0.02, ["musicnews"]),
}
WORDS = (
    "new report shows why this week city team fans market price storm star season "
    "deal record plan police court family study home world game first after says "
    "could best top big win loss rise fall break open close local national inside"
).split()


def _title(rng: np.random.Generator) -> str:
    return " ".join(rng.choice(WORDS, size=rng.integers(5, 14))).capitalize()


def _fmt_time(t: datetime) -> str:
    # MIND style: 11/13/2019 8:36:57 AM (no zero padding on month, day or hour)
    hour = t.hour % 12 or 12
    ampm = "AM" if t.hour < 12 else "PM"
    return f"{t.month}/{t.day}/{t.year} {hour}:{t.minute:02d}:{t.second:02d} {ampm}"


def make_sample(
    out_dir: Path = SAMPLE_DIR,
    n_users: int = 2000,
    n_news: int = 3000,
    n_train_impressions: int = 12000,
    n_dev_impressions: int = 3000,
    seed: int = 7,
) -> dict[str, Path]:
    """Write ``MINDsample_train`` and ``MINDsample_dev`` folders; return their paths."""
    rng = np.random.default_rng(seed)
    cats = list(CATEGORIES)
    cat_w = np.array([CATEGORIES[c][0] for c in cats])
    cat_w = cat_w / cat_w.sum()

    # Timeline: history weeks, then 6 training days, then 1 dev day (mirrors MIND's
    # setup of predicting a later day from earlier ones).
    hist_start = datetime(2019, 10, 12)
    train_start = datetime(2019, 11, 9)
    dev_start = datetime(2019, 11, 15)
    dev_end = datetime(2019, 11, 16)

    # --- articles ----------------------------------------------------------
    news_cat = rng.choice(len(cats), size=n_news, p=cat_w)
    span = (dev_end - hist_start).total_seconds()
    publish = np.array(
        [hist_start + timedelta(seconds=float(s)) for s in np.sort(rng.uniform(0, span, n_news))]
    )
    quality = rng.lognormal(0, 0.6, n_news)  # some articles are simply more clickable
    news_ids = [f"N{100000 + i}" for i in range(n_news)]
    news_rows = []
    for i, nid in enumerate(news_ids):
        cat = cats[news_cat[i]]
        sub = rng.choice(CATEGORIES[cat][1])
        abstract = "" if rng.random() < 0.06 else _title(rng) + ". " + _title(rng) + "."
        news_rows.append(
            "\t".join(
                [nid, cat, sub, _title(rng), abstract, f"https://example.com/{nid}", "[]", "[]"]
            )
        )

    # --- users -------------------------------------------------------------
    prefs = rng.dirichlet(cat_w * 8, size=n_users)  # each user leans to a few topics
    activity = rng.pareto(1.5, n_users) + 1  # a few heavy users, many light ones

    def history_for(u: int, before: datetime) -> list[str]:
        n = int(rng.geometric(1 / 25)) - 1
        if rng.random() < 0.05:  # cold-start users with no history
            n = 0
        pool = np.flatnonzero(publish < before)
        if n == 0 or len(pool) == 0:
            return []
        w = prefs[u, news_cat[pool]] * quality[pool]
        pick = rng.choice(pool, size=min(n, len(pool)), replace=False, p=w / w.sum())
        return [news_ids[j] for j in pick]

    user_hist = {u: history_for(u, train_start) for u in range(n_users)}

    def impressions(n: int, start: datetime, end: datetime, first_id: int) -> list[str]:
        rows = []
        users = rng.choice(n_users, size=n, p=activity / activity.sum())
        secs = (end - start).total_seconds()
        hour_w = np.array(
            [1, 1, 1, 1, 2, 4, 7, 9, 9, 8, 7, 7, 7, 7, 7, 7, 8, 8, 8, 7, 6, 4, 3, 2.0]
        )
        for k, u in enumerate(users):
            day = rng.integers(0, max(int(secs // 86400), 1))
            hour = rng.choice(24, p=hour_w / hour_w.sum())
            t = start + timedelta(days=int(day), hours=int(hour), seconds=int(rng.integers(3600)))
            # Candidates: articles published in the 36 hours before the impression.
            fresh = np.flatnonzero((publish <= t) & (publish > t - timedelta(hours=36)))
            if len(fresh) < 2:
                continue
            n_cand = int(np.clip(rng.lognormal(2.6, 0.8), 2, min(120, len(fresh))))
            cand = rng.choice(fresh, size=n_cand, replace=False)
            age_h = np.array([(t - publish[j]).total_seconds() / 3600 for j in cand])
            score = prefs[u, news_cat[cand]] * quality[cand] * np.exp(-age_h / 18)
            p = np.clip(score / score.max() * 0.35, 0.005, 0.6)
            clicks = rng.random(n_cand) < p
            if not clicks.any():  # every MIND impression has at least one click
                clicks[np.argmax(score + rng.normal(0, 0.05, n_cand))] = True
            imp = " ".join(f"{news_ids[j]}-{int(c)}" for j, c in zip(cand, clicks, strict=True))
            rows.append(
                "\t".join([str(first_id + k), f"U{u}", _fmt_time(t), " ".join(user_hist[u]), imp])
            )
        return rows

    out = {}
    for split, (n, s, e, first) in {
        "train": (n_train_impressions, train_start, dev_start, 1),
        "dev": (n_dev_impressions, dev_start, dev_end, 1),
    }.items():
        d = out_dir / f"MINDsample_{split}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "news.tsv").write_text("\n".join(news_rows) + "\n", encoding="utf-8")
        (d / "behaviors.tsv").write_text(
            "\n".join(impressions(n, s, e, first)) + "\n", encoding="utf-8"
        )
        out[split] = d
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write a synthetic MIND-format sample")
    parser.add_argument("--out", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    for split, path in make_sample(args.out, seed=args.seed).items():
        print(f"{split}: {path}")


if __name__ == "__main__":
    main()
