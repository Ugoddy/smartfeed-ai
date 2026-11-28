"""Ranking metrics checked against hand-computed values and the MIND reference implementation."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from smartfeed.evaluation.metrics import ranking_metrics


def mind_reference(y, s):
    """Straight port of the MIND competition's evaluation.py for one impression."""
    order = np.argsort(s)[::-1]
    yt = np.take(y, order)

    def dcg(k):
        g = yt[:k]
        return np.sum((2**g - 1) / np.log2(np.arange(len(g)) + 2))

    def idcg(k):
        g = np.sort(y)[::-1][:k]
        return np.sum((2**g - 1) / np.log2(np.arange(len(g)) + 2))

    mrr = np.sum(yt / (np.arange(len(yt)) + 1)) / np.sum(yt)
    return {
        "auc": roc_auc_score(y, s),
        "mrr": mrr,
        "ndcg@5": dcg(5) / idcg(5),
        "ndcg@10": dcg(10) / idcg(10),
    }


def test_perfect_and_worst_ranking() -> None:
    qid = [1, 1, 1, 1]
    y = [1, 0, 0, 0]
    best = ranking_metrics(qid, y, [4, 3, 2, 1])
    assert best["auc"] == pytest.approx(1.0)
    assert best["mrr"] == pytest.approx(1.0)
    assert best["ndcg@5"] == pytest.approx(1.0)
    worst = ranking_metrics(qid, y, [1, 2, 3, 4])
    assert worst["auc"] == pytest.approx(0.0)
    assert worst["mrr"] == pytest.approx(0.25)
    assert worst["ndcg@5"] == pytest.approx(1 / np.log2(5))


def test_matches_mind_reference_on_random_impressions() -> None:
    rng = np.random.default_rng(1)
    qid, y, s, refs = [], [], [], []
    for q in range(200):
        n = rng.integers(2, 60)
        yq = (rng.random(n) < 0.1).astype(int)
        yq[rng.integers(n)] = 1
        if yq.all():
            yq[0] = 0
        sq = rng.random(n)  # continuous, so no ties
        qid += [q] * n
        y += list(yq)
        s += list(sq)
        refs.append(mind_reference(yq, sq))
    got = ranking_metrics(np.array(qid), np.array(y), np.array(s))
    for k in ("auc", "mrr", "ndcg@5", "ndcg@10"):
        assert got[k] == pytest.approx(np.mean([r[k] for r in refs]), abs=1e-9)
    assert got["impressions"] == 200


def test_skips_impressions_without_both_classes() -> None:
    got = ranking_metrics([1, 1, 2, 2], [1, 1, 1, 0], [0.1, 0.2, 0.9, 0.1])
    assert got["impressions"] == 1
    assert got["auc"] == pytest.approx(1.0)


def test_constant_scores_give_chance_auc() -> None:
    rng = np.random.default_rng(2)
    qid = np.repeat(np.arange(500), 20)
    y = (rng.random(len(qid)) < 0.1).astype(int)
    y[::20] = 1
    got = ranking_metrics(qid, y, np.zeros(len(qid)))
    assert got["auc"] == pytest.approx(0.5)
