"""Baselines and LightGBM LambdaRank models, evaluated on the MIND dev day.

Time-aware protocol, so no result depends on seeing the future:

* fit on train impressions from Nov 9-13
* early-stop (and tune) on Nov 14, the last training day
* refit on all of Nov 9-14 with the chosen settings and number of trees
* report on the dev day, Nov 15, which none of the steps above has seen

Usage:
    python -m smartfeed.models.ranker --phase 2          # Phase 2 features, default settings
    python -m smartfeed.models.ranker --phase 3          # Phase 3 features + tuning
    python -m smartfeed.models.ranker --phase 3 --sample # synthetic sample (smoke test)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from smartfeed.config import MODELS_DIR, REPORTS_DIR
from smartfeed.evaluation.metrics import ranking_metrics
from smartfeed.features.build import (
    CATEGORICAL,
    FEATURE_GROUPS,
    FEATURES,
    PHASE2_FEATURES,
    load_features,
)

log = logging.getLogger(__name__)

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [5, 10],
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambdarank_truncation_level": 20,
    "lambda_l2": 0.0,
    "verbose": -1,
    "seed": 42,
    "num_threads": 0,
}

# Search space for Phase 3 tuning (sampled at random, scored on Nov 14)
SEARCH_SPACE = {
    "num_leaves": [31, 63, 127, 255],
    "min_data_in_leaf": [50, 100, 200, 500, 1000],
    "feature_fraction": [0.6, 0.7, 0.8, 0.9],
    "lambda_l2": [0.0, 1.0, 10.0],
    "lambdarank_truncation_level": [10, 20, 40],
    "learning_rate": [0.03, 0.05, 0.08],
}

FEATURE_SETS = {2: PHASE2_FEATURES, 3: FEATURES}


def model_path(name: str, phase: int):
    return MODELS_DIR / f"lambdarank_{name}_phase{phase}.txt"


def baseline_scores(df: pd.DataFrame, seed: int = 0) -> dict[str, np.ndarray]:
    """Simple rankers a model has to beat. Higher score = shown higher."""
    rng = np.random.default_rng(seed)
    return {
        "Random": rng.random(len(df)),
        "Most recent": -df["age_hours"].to_numpy(),
        "Most popular (all time)": df["clicks_all"].to_numpy(),
        "Most popular (last 24 h)": df["clicks_24h"].to_numpy(),
        "Highest CTR (last 24 h)": df["ctr_24h"].to_numpy(),
        "Topic affinity": df["cat_affinity"].to_numpy() + 1e-3 * df["rank_clicks_24h"].to_numpy(),
        "Text similarity": df["title_sim"].fillna(-1).to_numpy(),
    }


def _group_sizes(qid: pd.Series) -> np.ndarray:
    # rows of one impression are contiguous (built that way), so run-lengths give group sizes
    change = np.flatnonzero(np.diff(qid.to_numpy())) + 1
    return np.diff(np.concatenate([[0], change, [len(qid)]]))


def _dataset(
    df: pd.DataFrame, features: list[str], reference: lgb.Dataset | None = None
) -> lgb.Dataset:
    return lgb.Dataset(
        df[features],
        label=df["clicked"].to_numpy(),
        group=_group_sizes(df["qid"]),
        categorical_feature=[c for c in CATEGORICAL if c in features],
        reference=reference,
        free_raw_data=False,
        params={"feature_pre_filter": False},  # lets min_data_in_leaf change between trials
    )


def _split_last_day(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.sort_values(["qid"], kind="stable")
    day = train["time"].dt.normalize()
    fit, valid = train[day < day.max()], train[day == day.max()]
    if fit.empty:  # tiny samples may cover a single day
        fit = valid = train
    return fit, valid


@dataclass
class TrainResult:
    model: lgb.Booster
    best_iteration: int
    valid_ndcg10: float
    params: dict
    features: list[str]


def fit_early_stopped(
    dfit: lgb.Dataset, dvalid: lgb.Dataset, params: dict, max_rounds: int, patience: int
) -> tuple[int, float]:
    booster = lgb.train(
        params,
        dfit,
        num_boost_round=max_rounds,
        valid_sets=[dvalid],
        valid_names=["last_train_day"],
        callbacks=[lgb.early_stopping(patience, verbose=False)],
    )
    best = booster.best_iteration or max_rounds
    return best, booster.best_score["last_train_day"]["ndcg@10"]


def train_ranker(
    train: pd.DataFrame,
    features: list[str] = FEATURES,
    params: dict | None = None,
    max_rounds: int = 2000,
    patience: int = 50,
) -> TrainResult:
    """Early-stop on the last training day, then refit on every training day."""
    params = {**PARAMS, **(params or {})}
    fit, valid = _split_last_day(train)
    t0 = time.time()
    dfit = _dataset(fit, features)
    best, score = fit_early_stopped(
        dfit, _dataset(valid, features, dfit), params, max_rounds, patience
    )
    log.info("early stopping: %d trees, nDCG@10 %.4f (%.0fs)", best, score, time.time() - t0)
    final = lgb.train(params, _dataset(train.sort_values("qid", kind="stable"), features), best)
    log.info("refit on all training days (%.0fs)", time.time() - t0)
    return TrainResult(final, best, score, params, list(features))


def tune(
    train: pd.DataFrame,
    features: list[str] = FEATURES,
    n_trials: int = 8,
    seed: int = 0,
    max_rounds: int = 2000,
    patience: int = 40,
) -> pd.DataFrame:
    """Random search scored by nDCG@10 on the last training day (never on dev)."""
    rng = np.random.default_rng(seed)
    fit, valid = _split_last_day(train)
    dfit = _dataset(fit, features)
    dvalid = _dataset(valid, features, dfit)
    trials = [{}]  # trial 0 = default settings
    while len(trials) < n_trials:
        trials.append({k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()})
    rows = []
    for i, overrides in enumerate(trials):
        t0 = time.time()
        params = {**PARAMS, **overrides}
        best, score = fit_early_stopped(dfit, dvalid, params, max_rounds, patience)
        rows.append(
            {
                "trial": i,
                **{k: params[k] for k in SEARCH_SPACE},
                "trees": best,
                "valid_ndcg@10": score,
                "seconds": round(time.time() - t0),
            }
        )
        log.info("trial %d: nDCG@10 %.4f with %d trees (%.0fs)", i, score, best, time.time() - t0)
    return pd.DataFrame(rows).sort_values("valid_ndcg@10", ascending=False)


def rolling_validation(
    train: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    n_days: int = 2,
    params: dict | None = None,
    max_rounds: int = 2000,
    patience: int = 40,
) -> pd.DataFrame:
    """Score feature sets on each of the last ``n_days`` training days.

    For validation day d: fit on days before d, early-stop on d. A feature group is only worth
    keeping if it helps on every validation day, not just one. The dev day is never touched.
    """
    params = {**PARAMS, **(params or {})}
    train = train.sort_values("qid", kind="stable")
    day = train["time"].dt.normalize()
    rows = []
    for d in sorted(day.unique())[-n_days:]:
        fit, valid = train[day < d], train[day == d]
        for name, feats in feature_sets.items():
            t0 = time.time()
            dfit = _dataset(fit, feats)
            best, score = fit_early_stopped(
                dfit, _dataset(valid, feats, dfit), params, max_rounds, patience
            )
            rows.append(
                {
                    "validation_day": str(pd.Timestamp(d).date()),
                    "features": name,
                    "n_features": len(feats),
                    "trees": best,
                    "ndcg@10": score,
                }
            )
            log.info(
                "%s %s: nDCG@10 %.4f (%d trees, %.0fs)",
                rows[-1]["validation_day"],
                name,
                score,
                best,
                time.time() - t0,
            )
            del dfit
    return pd.DataFrame(rows)


def evaluate(
    dev: pd.DataFrame,
    models: dict[str, tuple[lgb.Booster, list[str]]] | None = None,
    baselines: bool = True,
) -> pd.DataFrame:
    """Dev-day metrics for the baselines and for models given as name -> (model, features)."""
    scores = baseline_scores(dev) if baselines else {}
    for name, (model, features) in (models or {}).items():
        scores[name] = model.predict(dev[features])
    rows = [
        {"model": name, **ranking_metrics(dev["qid"].to_numpy(), dev["clicked"].to_numpy(), s)}
        for name, s in scores.items()
    ]
    return pd.DataFrame(rows).set_index("model")


def feature_importance(model: lgb.Booster) -> pd.DataFrame:
    gain = model.feature_importance(importance_type="gain")
    return (
        pd.DataFrame({"feature": model.feature_name(), "gain": gain})
        .assign(share=lambda d: d["gain"] / d["gain"].sum())
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )


def load_model(name: str, phase: int) -> lgb.Booster:
    return lgb.Booster(model_file=str(model_path(name, phase)))


def _save(result: TrainResult, name: str, phase: int) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    result.model.save_model(str(model_path(name, phase)))


def run_phase2(name: str = "mind_small", max_rounds: int = 2000):
    train, dev = load_features(name)
    result = train_ranker(train, PHASE2_FEATURES, max_rounds=max_rounds)
    table = evaluate(dev, {"LightGBM LambdaRank": (result.model, PHASE2_FEATURES)})
    _save(result, name, 2)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": name,
        "protocol": "fit Nov 9-13, early-stop on Nov 14, refit Nov 9-14, evaluate on dev Nov 15",
        "trees": result.best_iteration,
        "params": {k: v for k, v in PARAMS.items() if k != "num_threads"},
        "dev_metrics": table.round(4).reset_index().to_dict(orient="records"),
        "feature_importance": feature_importance(result.model).round(4).to_dict("records"),
    }
    (REPORTS_DIR / f"phase2_{name}.json").write_text(json.dumps(report, indent=2))
    return table, result


def select_feature_groups(ablation: pd.DataFrame) -> tuple[list[str], dict[str, bool]]:
    """Keep a Phase 3 feature group only if removing it hurts on *every* validation day.

    ``ablation`` comes from :func:`rolling_validation` with the sets "all" and "minus <group>".
    """
    pivot = ablation.pivot(index="features", columns="validation_day", values="ndcg@10")
    keep = {g: bool((pivot.loc["all"] > pivot.loc[f"minus {g}"]).all()) for g in FEATURE_GROUPS}
    dropped = {f for g, k in keep.items() if not k for f in FEATURE_GROUPS[g]}
    return [f for f in FEATURES if f not in dropped], keep


def run_phase3(name: str = "mind_small", max_rounds: int = 2000, reuse_ablation: bool = True):
    """Phase 3: pick feature groups on two validation days, train once, report on dev.

    1. ablation: all features vs all minus each new group, on Nov 13 and Nov 14 (dev unseen)
    2. keep groups that help on both days; default settings (single-day tuning gains were within
       day-to-day noise, see ``tune``)
    3. refit on Nov 9-14 and evaluate on the dev day once
    """
    from smartfeed.models.explain import shap_summary

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ablation_path = REPORTS_DIR / f"phase3_{name}_ablation.json"
    train, _ = load_features(name)
    if reuse_ablation and ablation_path.exists():
        ablation = pd.read_json(ablation_path)
    else:
        sets = {"phase 2": PHASE2_FEATURES, "all": FEATURES}
        sets |= {
            f"minus {g}": [f for f in FEATURES if f not in cols]
            for g, cols in FEATURE_GROUPS.items()
        }
        ablation = rolling_validation(train, sets, n_days=2, max_rounds=max_rounds)
        ablation.to_json(ablation_path, orient="records", indent=2)
    selected, keep = select_feature_groups(ablation)
    log.info("feature groups kept: %s -> %d features", keep, len(selected))

    final = train_ranker(train, selected, max_rounds=max_rounds)
    _save(final, name, 3)
    del train
    _, dev = load_features(name)
    models = {"Phase 3 model": (final.model, selected)}
    if model_path(name, 2).exists():
        models = {"Phase 2 model": (load_model(name, 2), PHASE2_FEATURES), **models}
    table = evaluate(dev, models)
    shap = shap_summary(final.model, dev, selected)
    report = {
        "dataset": name,
        "protocol": (
            "feature groups chosen on Nov 13 and Nov 14 (each fit on earlier days); final model "
            "fit Nov 9-13, early-stopped on Nov 14, refit Nov 9-14, evaluated once on dev Nov 15"
        ),
        "groups_kept": keep,
        "features": selected,
        "trees": final.best_iteration,
        "params": {k: v for k, v in final.params.items() if k != "num_threads"},
        "ablation": ablation.round(4).to_dict("records"),
        "dev_metrics": table.round(4).reset_index().to_dict(orient="records"),
        "feature_importance": feature_importance(final.model).round(4).to_dict("records"),
        "shap_mean_abs": shap.round(5).to_dict("records"),
    }
    (REPORTS_DIR / f"phase3_{name}.json").write_text(json.dumps(report, indent=2, default=float))
    return table, final


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the ranker")
    parser.add_argument("--phase", type=int, choices=(2, 3), default=3)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--max-rounds", type=int, default=2000)
    parser.add_argument("--rerun-ablation", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    name = "sample" if args.sample else "mind_small"
    if args.phase == 2:
        table, _ = run_phase2(name, args.max_rounds)
    else:
        table, _ = run_phase3(name, args.max_rounds, reuse_ablation=not args.rerun_ablation)
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
