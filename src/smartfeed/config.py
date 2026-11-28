"""Project paths and dataset locations.

Everything else in the project imports paths from here, so moving the data
folder (for example to S3 in a later phase) only needs a change in one place.
The data root can be overridden with the SMARTFEED_DATA_DIR environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SMARTFEED_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# MIND-small: 50,000 sampled users, with a train split and a dev (validation) split.
# The official site (msnews.github.io) now links to the Hugging Face copy. The old Azure
# blob storage refuses public access and the `recommenders` mirror no longer resolves;
# they are kept as fallbacks in case either comes back. Tried in order.
MIND_MIRRORS: list[str] = [
    "https://huggingface.co/datasets/yjw1029/MIND/resolve/main",
    "https://mind201910small.blob.core.windows.net/release",
    "https://recodatasets.z20.web.core.windows.net/newsrec",
]

MIND_SPLITS = ("train", "dev")
MIND_SIZES = ("small", "large")


def mind_zip_name(split: str, size: str = "small") -> str:
    """File name of a MIND archive, e.g. ``MINDsmall_train.zip``."""
    _check(split, size)
    return f"MIND{size}_{split}.zip"


def mind_split_dir(split: str, size: str = "small", root: Path | None = None) -> Path:
    """Folder that holds the extracted ``behaviors.tsv`` and ``news.tsv`` for a split."""
    _check(split, size)
    return (root or RAW_DIR) / f"MIND{size}_{split}"


def _check(split: str, size: str) -> None:
    if split not in MIND_SPLITS:
        raise ValueError(f"split must be one of {MIND_SPLITS}, got {split!r}")
    if size not in MIND_SIZES:
        raise ValueError(f"size must be one of {MIND_SIZES}, got {size!r}")
