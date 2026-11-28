"""Baselines and a LightGBM LambdaRank model, evaluated on the MIND dev day.

Time-aware protocol, so no result depends on seeing the future:

* fit on train impressions from Nov 9-13
* early-stop on Nov 14 (the last training day)
* refit on all of Nov 9-14 with the chosen number of trees
* report on the dev day, Nov 15, which neither step has seen

Usage:
    python -m smartfeed.models.ranker            # MIND-small features
    python -m smartfeed.models.ranker --sample   # synthetic sample (fast smoke test)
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
from smartfeed.features.build import CATEGORICAL, FEATURES, load_features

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
    "verbose": -1,
    "seed": 42,
    "num_threads": 0,
}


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


def _dataset(df: pd.DataFrame, reference: lgb.Dataset | None = None) -> lgb.Dataset:
    return lgb.Dataset(
        df[FEATURES],
        label=df["clicked"].to_numpy(),
        group=_group_sizes(df["qid"]),
        categorical_feature=CATEGORICAL,
        reference=reference,
        free_raw_data=False,
    )


@dataclass
class TrainResult:
    model: lgb.Booster
    best_iteration: int
    valid_ndcg10: float


def train_ranker(
    train: pd.DataFrame, params: dict | None = None, max_rounds: int = 2000, patience: int = 50
) -> TrainResult:
    """Early-stop on the last training day, then refit on every training day."""
    params = {**PARAMS, **(params or {})}
    train = train.sort_values(["qid"], kind="stable")
    day = train["time"].dt.normalize()
    last_day = day.max()
    fit, valid = train[day < last_day], train[day == last_day]
    if fit.empty:  # tiny samples may cover a single day
        fit = valid = train

    t0 = time.time()
    dfit = _dataset(fit)
    dvalid = _dataset(valid, reference=dfit)
    booster = lgb.train(
        params,
        dfit,
        num_boost_round=max_rounds,
        valid_sets=[dvalid],
        valid_names=["last_train_day"],
        callbacks=[lgb.early_stopping(patience, verbose=False), lgb.log_evaluation(100)],
    )
    best = booster.best_iteration or max_rounds
    valid_ndcg10 = booster.best_score["last_train_day"]["ndcg@10"]
    log.info("early stopping: %d trees, nDCG@10 %.4f (%.0fs)", best, valid_ndcg10, time.time() - t0)

    final = lgb.train(params, _dataset(train), num_boost_round=best)
    log.info("refit on all training days (%.0fs)", time.time() - t0)
    return TrainResult(final, best, valid_ndcg10)


def evaluate(dev: pd.DataFrame, model: lgb.Booster | None = None) -> pd.DataFrame:
    """Metrics for every baseline (and the model, if given) on the dev day."""
    rows = []
    scores = baseline_scores(dev)
    if model is not None:
        scores["LightGBM LambdaRank"] = model.predict(dev[FEATURES])
    for name, s in scores.items():
        m = ranking_metrics(dev["qid"].to_numpy(), dev["clicked"].to_numpy(), s)
        rows.append({"model": name, **m})
    return pd.DataFrame(rows).set_index("model")


def feature_importance(model: lgb.Booster) -> pd.DataFrame:
    gain = model.feature_importance(importance_type="gain")
    return (
        pd.DataFrame({"feature": model.feature_name(), "gain": gain})
        .assign(share=lambda d: d["gain"] / d["gain"].sum())
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )


def run(name: str = "mind_small", max_rounds: int = 2000) -> tuple[pd.DataFrame, TrainResult]:
    train, dev = load_features(name)
    result = train_ranker(train, max_rounds=max_rounds)
    table = evaluate(dev, result.model)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    result.model.save_model(str(MODELS_DIR / f"lambdarank_{name}.txt"))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": name,
        "protocol": "fit Nov 9-13, early-stop on Nov 14, refit Nov 9-14, evaluate on dev Nov 15",
        "trees": result.best_iteration,
        "params": {k: v for k, v in PARAMS.items() if k != "num_threads"},
        "dev_metrics": table.round(4).reset_index().to_dict(orient="records"),
        "feature_importance": feature_importance(result.model).round(4).to_dict(orient="records"),
    }
    (REPORTS_DIR / f"phase2_{name}.json").write_text(json.dumps(report, indent=2))
    return table, result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the ranker")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--max-rounds", type=int, default=2000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    table, _ = run("sample" if args.sample else "mind_small", args.max_rounds)
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
