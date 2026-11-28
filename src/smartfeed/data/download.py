"""Download and extract MIND archives.

Usage:
    python -m smartfeed.data.download                 # MIND-small train + dev
    python -m smartfeed.data.download --split dev     # just the dev split
    python -m smartfeed.data.download --size large    # the full dataset (several GB)

The Hugging Face copy is gated: if the download is refused, sign in at huggingface.co,
accept the terms on https://huggingface.co/datasets/yjw1029/MIND, download the zips in
your browser and run:
    python -m smartfeed.data.download --from-zip path/to/MINDsmall_train.zip
"""

from __future__ import annotations

import argparse
import logging
import shutil
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from smartfeed.config import MIND_MIRRORS, MIND_SPLITS, RAW_DIR, mind_split_dir, mind_zip_name

log = logging.getLogger(__name__)

REQUIRED_FILES = ("behaviors.tsv", "news.tsv")


def is_extracted(split_dir: Path) -> bool:
    return all((split_dir / name).is_file() for name in REQUIRED_FILES)


def _download(url: str, dest: Path, timeout: int = 30) -> None:
    """Stream ``url`` to ``dest`` via a temporary file so a cut-off download never
    leaves a half-written zip that looks complete."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0)) or None
        with (
            open(tmp, "wb") as fh,
            tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar,
        ):
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)


def extract(zip_path: Path, split_dir: Path) -> Path:
    """Extract a MIND zip into ``split_dir`` and check the expected files are there."""
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"{zip_path} is not a valid zip file")
    split_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(split_dir)
    # Some archives wrap their files in a folder; flatten it.
    if not is_extracted(split_dir):
        for name in REQUIRED_FILES:
            found = next(split_dir.rglob(name), None)
            if found is not None:
                shutil.move(str(found), split_dir / name)
    if not is_extracted(split_dir):
        raise FileNotFoundError(f"{zip_path} did not contain {REQUIRED_FILES}")
    return split_dir


def download_mind(
    split: str = "train",
    size: str = "small",
    root: Path = RAW_DIR,
    mirrors: list[str] | None = None,
    force: bool = False,
) -> Path:
    """Make sure one MIND split is downloaded and extracted; return its folder."""
    split_dir = mind_split_dir(split, size, root)
    if is_extracted(split_dir) and not force:
        log.info("%s already present, skipping", split_dir)
        return split_dir

    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / mind_zip_name(split, size)
    errors: list[str] = []
    if not zip_path.exists() or force:
        for base in mirrors or MIND_MIRRORS:
            url = f"{base}/{zip_path.name}"
            try:
                log.info("Downloading %s", url)
                _download(url, zip_path)
                break
            except requests.RequestException as exc:
                errors.append(f"{url}: {exc}")
                log.warning("Mirror failed: %s", exc)
        else:
            raise RuntimeError(
                "Could not download MIND from any mirror.\n  "
                + "\n  ".join(errors)
                + "\nThe Hugging Face copy is gated: sign in, accept the terms at "
                "https://huggingface.co/datasets/yjw1029/MIND, download the zip in your browser, "
                "then run "
                "`python -m smartfeed.data.download --from-zip <path>`."
            )
    return extract(zip_path, split_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the MIND dataset")
    parser.add_argument("--split", nargs="+", default=list(MIND_SPLITS), choices=MIND_SPLITS)
    parser.add_argument("--size", default="small", choices=("small", "large"))
    parser.add_argument("--root", type=Path, default=RAW_DIR)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument(
        "--from-zip", type=Path, nargs="+", help="extract zips you downloaded manually"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.from_zip:
        for zp in args.from_zip:
            # MINDsmall_train.zip -> data/raw/MINDsmall_train
            out = extract(zp, args.root / zp.stem)
            print(f"Extracted {zp} -> {out}")
        return

    for split in args.split:
        out = download_mind(split, args.size, args.root, force=args.force)
        print(f"{split}: {out}")


if __name__ == "__main__":
    main()
