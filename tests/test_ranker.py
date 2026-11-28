"""Model-selection logic: feature groups must help on every validation day to be kept."""

from __future__ import annotations

import pandas as pd

from smartfeed.features.build import FEATURE_GROUPS, FEATURES
from smartfeed.models.ranker import select_feature_groups


def _ablation(scores: dict[str, tuple[float, float]]) -> pd.DataFrame:
    rows = []
    for name, (d1, d2) in scores.items():
        rows += [
            {"validation_day": "2019-11-13", "features": name, "ndcg@10": d1},
            {"validation_day": "2019-11-14", "features": name, "ndcg@10": d2},
        ]
    return pd.DataFrame(rows)


def test_group_kept_only_if_it_helps_on_every_day() -> None:
    ablation = _ablation(
        {
            "all": (0.44, 0.42),
            "minus entities": (0.43, 0.41),  # entities help on both days -> keep
            "minus trending topics": (0.43, 0.43),  # helps one day, hurts the other -> drop
        }
    )
    selected, keep = select_feature_groups(ablation)
    assert keep == {"trending topics": False, "entities": True}
    assert not set(FEATURE_GROUPS["trending topics"]) & set(selected)
    assert set(FEATURE_GROUPS["entities"]) <= set(selected)
    assert selected == [f for f in FEATURES if f in selected]  # order preserved


def test_ties_do_not_count_as_help() -> None:
    ablation = _ablation(
        {"all": (0.44, 0.42), "minus entities": (0.44, 0.41), "minus trending topics": (0.4, 0.4)}
    )
    _, keep = select_feature_groups(ablation)
    assert keep == {"trending topics": True, "entities": False}
