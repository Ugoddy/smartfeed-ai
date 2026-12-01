"""Topic classifier for live posts: text -> MIND category and subcategory.

Bluesky posts carry no topic labels, but the ranking model needs a category and subcategory for
every article. This classifier learns them from MIND's news titles and abstracts (TF-IDF over
words and word pairs, then logistic regression). Its confidence also acts as a "newsiness"
filter: posts that look nothing like news get low confidence and are left out of the feed.

Usage:
    python -m smartfeed.live.classifier            # train on MIND-small, report accuracy
    python -m smartfeed.live.classifier --sample   # synthetic sample
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import train_test_split

from smartfeed.config import MODELS_DIR, REPORTS_DIR
from smartfeed.data.mind import load_processed

log = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MIN_SUBCATEGORY_EXAMPLES = 50  # rarer subcategories are predicted at category level only
MIN_CATEGORY_EXAMPLES = 20  # a handful of MIND categories have 1-2 articles; skip those


def clean_text(text: str) -> str:
    text = URL_RE.sub(" ", text or "")
    text = re.sub(r"[@#](\w+)", r"\1", text)  # keep hashtag / mention words, drop the symbol
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class Prediction:
    category: str
    subcategory: str
    confidence: float  # probability of the predicted category


class TopicClassifier:
    def __init__(self, seed: int = 0) -> None:
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=3,
            max_features=60_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.cat_model = LogisticRegression(max_iter=200, C=4.0, random_state=seed)
        # ~100 subcategory classes: a linear model trained by SGD is far faster than lbfgs
        self.sub_model = SGDClassifier(
            loss="log_loss", alpha=2e-6, max_iter=15, tol=None, random_state=seed
        )
        self.sub_to_cat: dict[str, str] = {}
        self.report: dict = {}

    @staticmethod
    def _texts(news: pd.DataFrame) -> pd.Series:
        return (news["title"].fillna("") + " " + news["abstract"].fillna("")).map(clean_text)

    def fit(self, news: pd.DataFrame, test_size: float = 0.2, seed: int = 0) -> TopicClassifier:
        news = news.drop_duplicates("news_id").reset_index(drop=True)
        cat_counts = news["category"].astype(str).value_counts()
        keep = news["category"].astype(str).map(cat_counts) >= MIN_CATEGORY_EXAMPLES
        news = news[keep].reset_index(drop=True)
        cat = news["category"].astype(str)
        sub = news["subcategory"].astype(str)
        counts = sub.value_counts()
        sub = sub.where(sub.map(counts) >= MIN_SUBCATEGORY_EXAMPLES, "other_" + cat)
        self.sub_to_cat = dict(zip(sub, cat, strict=True))
        text = self._texts(news)

        # held-out accuracy first, then refit on everything
        tr, te = train_test_split(
            np.arange(len(news)), test_size=test_size, random_state=seed, stratify=cat
        )
        X = self.vectorizer.fit_transform(text.iloc[tr])
        self.cat_model.fit(X, cat.iloc[tr])
        self.sub_model.fit(X, sub.iloc[tr])
        Xte = self.vectorizer.transform(text.iloc[te])
        proba = self.cat_model.predict_proba(Xte)
        pred_cat = self.cat_model.classes_[proba.argmax(1)]
        conf = proba.max(1)
        acc = float((pred_cat == cat.iloc[te].to_numpy()).mean())
        sub_acc = float((self.sub_model.predict(Xte) == sub.iloc[te].to_numpy()).mean())
        confident = conf >= 0.5
        self.report = {
            "train_articles": int(len(tr)),
            "test_articles": int(len(te)),
            "categories": int(cat.nunique()),
            "subcategory_classes": int(sub.nunique()),
            "category_accuracy": round(acc, 4),
            "subcategory_accuracy": round(sub_acc, 4),
            "share_with_confidence_ge_0.5": round(float(confident.mean()), 4),
            "category_accuracy_when_confidence_ge_0.5": round(
                float((pred_cat[confident] == cat.iloc[te].to_numpy()[confident]).mean()), 4
            ),
            "majority_class_accuracy": round(
                float(cat.iloc[te].value_counts(normalize=True).iloc[0]), 4
            ),
        }
        X_all = self.vectorizer.fit_transform(text)
        self.cat_model.fit(X_all, cat)
        self.sub_model.fit(X_all, sub)
        self.shrink()
        return self

    def shrink(self) -> TopicClassifier:
        """Store weights as float32: halves the file, predictions unchanged to ~1e-6."""
        for m in (self.cat_model, self.sub_model):
            m.coef_ = m.coef_.astype(np.float32)
            m.intercept_ = m.intercept_.astype(np.float64)
        return self

    def _proba(self, which: str, X) -> np.ndarray:
        """Same probabilities as ``predict_proba``, ~10x faster on the live stream.

        scikit-learn multiplies by ``coef_.T``, a non-contiguous view that scipy copies on every
        call (26 MB for the subcategory model). Here the transposed weights are laid out once.
        """
        cache = self.__dict__.setdefault("_weights", {})
        if which not in cache:
            m = self.cat_model if which == "cat" else self.sub_model
            cache[which] = (
                np.ascontiguousarray(m.coef_.T, dtype=np.float64),
                np.asarray(m.intercept_, dtype=np.float64),
            )
        w, b = cache[which]
        d = np.asarray(X @ w) + b
        if which == "cat":  # multinomial logistic regression: softmax
            d -= d.max(axis=1, keepdims=True)
            e = np.exp(d)
            return e / e.sum(axis=1, keepdims=True)
        p = 1.0 / (1.0 + np.exp(-d))  # one-vs-rest log-loss SGD: sigmoids, normalised
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, texts: list[str]) -> list[Prediction]:
        X = self.vectorizer.transform([clean_text(t) for t in texts])
        cat_p = self._proba("cat", X)
        sub_p = self._proba("sub", X)
        out = []
        for i in range(len(texts)):
            cat = self.cat_model.classes_[cat_p[i].argmax()]
            # best subcategory that belongs to the predicted category
            order = np.argsort(-sub_p[i])
            sub = next(
                (
                    self.sub_model.classes_[j]
                    for j in order
                    if self.sub_to_cat.get(self.sub_model.classes_[j]) == cat
                ),
                "",
            )
            if sub.startswith("other_"):
                sub = ""
            out.append(Prediction(str(cat), str(sub), float(cat_p[i].max())))
        return out


def classifier_path(name: str = "mind_small"):
    return MODELS_DIR / f"topic_classifier_{name}.joblib"


def train(name: str = "mind_small") -> TopicClassifier:
    prefix = "MINDsmall" if name == "mind_small" else "sample"
    news = pd.concat([load_processed(f"{prefix}_{s}").news for s in ("train", "dev")])
    clf = TopicClassifier().fit(news)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, classifier_path(name), compress=3)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"topic_classifier_{name}.json").write_text(json.dumps(clf.report, indent=2))
    return clf


def main(argv: list[str] | None = None) -> None:
    from smartfeed.live import classifier as module  # pickle under the importable module path

    parser = argparse.ArgumentParser(description="Train the live-post topic classifier")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    clf = module.train("sample" if args.sample else "mind_small")
    print(json.dumps(clf.report, indent=2))


if __name__ == "__main__":
    main()
