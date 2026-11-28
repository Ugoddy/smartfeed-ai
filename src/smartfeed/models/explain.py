"""Explanations for ranking scores using SHAP values (TreeSHAP, built into LightGBM).

For every candidate, LightGBM splits the model score into one contribution per feature plus a
constant, and the contributions add up exactly to the score. A positive contribution pushed
the article up the feed; a negative one pushed it down.

* :func:`shap_summary`: average absolute contribution per feature (global importance)
* :func:`explain`: the top reasons for each candidate, in plain words, for the API and dashboard
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

# Plain-English names for features, used in explanations shown to people
FEATURE_LABELS = {
    "category_code": "topic",
    "subcategory_code": "sub-topic",
    "title_words": "headline length",
    "abstract_words": "summary length",
    "title_entities": "named people/places in headline",
    "imps_all": "times shown so far",
    "clicks_all": "clicks so far",
    "ctr_all": "click rate so far",
    "imps_24h": "times shown in last 24 h",
    "clicks_24h": "clicks in last 24 h",
    "ctr_24h": "click rate in last 24 h",
    "imps_1h": "times shown in last hour",
    "clicks_1h": "clicks in last hour",
    "age_hours": "article age",
    "history_pop": "popularity in past reading",
    "history_len": "user's reading history size",
    "user_n_categories": "user's topic variety",
    "cat_affinity": "user reads this topic",
    "subcat_affinity": "user reads this sub-topic",
    "title_sim": "similar to what the user read",
    "in_history": "user already read it",
    "hour": "time of day",
    "n_candidates": "feed size",
    "rank_clicks_24h": "more clicked than others in feed",
    "rank_age": "older than others in feed",
    "rank_title_sim": "closer to user's interests than others in feed",
    "cat_ctr_24h": "topic trending (24 h click rate)",
    "subcat_ctr_24h": "sub-topic trending (24 h click rate)",
    "subcat_imps_24h": "sub-topic volume in last 24 h",
    "n_entities": "number of named entities",
    "entity_overlap": "mentions people/places the user read about",
    "entity_sim": "related to people/places the user follows",
    "rank_ctr_24h": "higher click rate than others in feed",
}


def contributions(model: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP contribution of every feature for every row (plus ``bias``); rows sum to the score."""
    raw = model.predict(X, pred_contrib=True)
    return pd.DataFrame(raw, columns=[*model.feature_name(), "bias"], index=X.index)


def shap_summary(
    model: lgb.Booster,
    df: pd.DataFrame,
    features: list[str],
    sample: int = 200_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Mean absolute SHAP value per feature on a random sample of rows."""
    rows = df if len(df) <= sample else df.sample(sample, random_state=seed)
    contrib = contributions(model, rows[features]).drop(columns="bias")
    out = contrib.abs().mean().rename("mean_abs_shap").reset_index()
    out.columns = ["feature", "mean_abs_shap"]
    out["label"] = out["feature"].map(FEATURE_LABELS).fillna(out["feature"])
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def explain(
    model: lgb.Booster, X: pd.DataFrame, top_k: int = 3, min_abs: float = 1e-6
) -> list[list[dict]]:
    """Top ``top_k`` reasons per row, strongest first, each as a dict:

    ``{"feature", "label", "value", "contribution", "direction"}``
    """
    contrib = contributions(model, X).drop(columns="bias")
    values = X[contrib.columns]
    out = []
    arr = contrib.to_numpy()
    order = np.argsort(-np.abs(arr), axis=1)[:, :top_k]
    for i in range(len(arr)):
        reasons = []
        for j in order[i]:
            c = float(arr[i, j])
            if abs(c) < min_abs:
                continue
            feat = contrib.columns[j]
            v = values.iat[i, j]
            reasons.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "value": None if pd.isna(v) else float(v),
                    "contribution": round(c, 4),
                    "direction": "up" if c > 0 else "down",
                }
            )
        out.append(reasons)
    return out
