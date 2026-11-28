"""Ranking metrics, computed per impression and then averaged (the MIND leaderboard protocol).

For each impression the candidates are sorted by predicted score and compared with the clicks:

* **AUC**   probability that a random clicked article is scored above a random non-clicked one
* **MRR**   mean reciprocal rank of the clicked articles
* **nDCG@k** discounted gain of clicks in the top k, divided by the best possible

Definitions match ``evaluation.py`` from the MIND competition. For AUC, tied scores count as
half a win (as in scikit-learn). For MRR and nDCG, ties are broken at random (seeded), so a
constant baseline cannot look good because of the order the rows happen to be in.
Impressions with no clicks, or with only clicks, are skipped because AUC is undefined there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["auc", "mrr", "ndcg@5", "ndcg@10"]


def ranking_metrics(
    qid: np.ndarray, y: np.ndarray, score: np.ndarray, seed: int = 0, per_query: bool = False
) -> dict[str, float] | pd.DataFrame:
    """Average AUC, MRR, nDCG@5 and nDCG@10 over impressions."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "qid": np.asarray(qid),
            "y": np.asarray(y, dtype="float64"),
            "raw": np.asarray(score, dtype="float64"),
        }
    )
    g = df.groupby("qid", sort=False)
    n_pos = g["y"].transform("sum")
    n = g["y"].transform("size")
    valid = (n_pos > 0) & (n_pos < n)
    df = df[valid].copy()
    # ties: AUC counts them as half (like sklearn); positions are broken at random
    df["s"] = df["raw"] + rng.uniform(0, 1e-9, len(df)) * np.maximum(1.0, np.abs(df["raw"]))
    g = df.groupby("qid", sort=False)

    # AUC via the rank-sum (Mann-Whitney) formula, average ranks for ties
    asc_rank = g["raw"].rank(method="average")
    pos_rank_sum = (asc_rank * df["y"]).groupby(df["qid"], sort=False).sum()
    p = g["y"].sum()
    neg = g["y"].size() - p
    auc = (pos_rank_sum - p * (p + 1) / 2) / (p * neg)

    # position of each candidate when sorted by score, best first
    pos = g["s"].rank(method="first", ascending=False).to_numpy()
    yv = df["y"].to_numpy()
    mrr = pd.Series(yv / pos).groupby(df["qid"].to_numpy(), sort=False).sum() / p.to_numpy()

    out = {"auc": auc, "mrr": mrr}
    disc = 1.0 / np.log2(np.arange(2, 302))
    ideal_cum = np.cumsum(disc)
    for k in (5, 10):
        gain = np.where(pos <= k, yv / np.log2(pos + 1), 0.0)
        dcg = pd.Series(gain).groupby(df["qid"].to_numpy(), sort=False).sum()
        ideal = ideal_cum[np.minimum(p.to_numpy(), k).astype(int) - 1]
        out[f"ndcg@{k}"] = dcg / ideal

    table = pd.DataFrame({k: np.asarray(v) for k, v in out.items()}, index=p.index)
    if per_query:
        return table
    result = {k: float(table[k].mean()) for k in METRICS}
    result["impressions"] = int(len(table))
    return result
