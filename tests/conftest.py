"""Shared fixtures: a small synthetic dataset, its features, artifacts and a quick model."""

from __future__ import annotations

import joblib
import pytest

from smartfeed.data.mind import load_split
from smartfeed.data.sample import make_sample
from smartfeed.features.build import FEATURES, build_features
from smartfeed.models.ranker import train_ranker


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("serving")
    paths = make_sample(
        root, n_users=300, n_news=600, n_train_impressions=1500, n_dev_impressions=300
    )
    table, artifacts = build_features(load_split(paths["train"]), load_split(paths["dev"]))
    art_path = root / "artifacts.joblib"
    joblib.dump(artifacts, art_path)
    train = table[table["split"] == "train"].drop(columns="split")
    model = train_ranker(train, FEATURES, max_rounds=20).model
    model_path = root / "model.txt"
    model.save_model(str(model_path))
    return table, art_path, model_path
