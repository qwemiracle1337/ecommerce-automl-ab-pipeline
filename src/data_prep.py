"""Dataset download, deduplication, and zero-leakage seasonal train/drift/A-B splitting."""

from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    AB_HOLDOUT_PATH,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DRIFT_TRAIN_BATCH_PATH,
    FEATURE_COLUMNS,
    NO_DRIFT_BATCH_PATH,
    RANDOM_SEED,
    RAW_CSV_PATH,
    REFERENCE_TRAIN_PATH,
    TARGET_COL,
    UCI_DATASET_ZIP_URL,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SPRING_MONTHS = ["Feb", "Mar", "May"]
PEAK_SEASON_MONTHS = ["Sep", "Oct", "Nov", "Dec"]


def download_dataset(dest_path: Path = RAW_CSV_PATH) -> Path:
    """Download the official UCI Online Shoppers Purchasing Intention CSV if absent."""
    if dest_path.exists():
        logger.info("Dataset already present at %s", dest_path)
        return dest_path

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading UCI Online Shoppers dataset from %s", UCI_DATASET_ZIP_URL)
    with urllib.request.urlopen(UCI_DATASET_ZIP_URL, timeout=60) as resp:
        archive_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError("No CSV file found in downloaded UCI archive")
        with zf.open(csv_names[0]) as src, open(dest_path, "wb") as dst:
            dst.write(src.read())

    logger.info("Saved raw dataset to %s", dest_path)
    return dest_path


def prepare_seasonal_splits(raw_path: Path = RAW_CSV_PATH) -> dict[str, Path]:
    """Deduplicate raw sessions and split into seasonal batches with zero leakage.

    Exact duplicates (125 rows, ~1.01% of raw UCI sessions) are removed BEFORE splitting
    so that no session can appear in both training and A/B holdout splits.

    Splits:
      - reference_train.csv:   80% of Spring (Feb/Mar/May) -> trains baseline Model A (Production)
      - batch_no_drift.csv:    20% of Spring (Feb/Mar/May) -> verifies PSI <= threshold (skip)
      - batch_drift_train.csv: 40% of Peak Season (Sep-Dec) -> triggers PSI > threshold & PyCaret
      - ab_holdout.csv:        60% of Peak Season (Sep-Dec) -> strictly unseen A/B test traffic
    """
    download_dataset(raw_path)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_removed = n_raw - len(df)
    logger.info("Removed %d exact duplicate rows (%d -> %d)", n_removed, n_raw, len(df))

    df[TARGET_COL] = df[TARGET_COL].astype(int)
    df["Weekend"] = df["Weekend"].astype(int)

    cols = FEATURE_COLUMNS + [TARGET_COL]

    # Also deduplicate feature rows inside each seasonal pool after dropping Month
    spring_df = (
        df[df["Month"].isin(SPRING_MONTHS)][cols]
        .drop_duplicates(subset=FEATURE_COLUMNS)
        .reset_index(drop=True)
    )
    peak_df = (
        df[df["Month"].isin(PEAK_SEASON_MONTHS)][cols]
        .drop_duplicates(subset=FEATURE_COLUMNS)
        .reset_index(drop=True)
    )

    ref_train, no_drift = train_test_split(
        spring_df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=spring_df[TARGET_COL],
    )
    drift_train, ab_holdout = train_test_split(
        peak_df,
        test_size=0.60,
        random_state=RANDOM_SEED,
        stratify=peak_df[TARGET_COL],
    )

    outputs = {
        "reference_train": REFERENCE_TRAIN_PATH,
        "batch_no_drift": NO_DRIFT_BATCH_PATH,
        "batch_drift_train": DRIFT_TRAIN_BATCH_PATH,
        "ab_holdout": AB_HOLDOUT_PATH,
    }
    ref_train.to_csv(REFERENCE_TRAIN_PATH, index=False)
    no_drift.to_csv(NO_DRIFT_BATCH_PATH, index=False)
    drift_train.to_csv(DRIFT_TRAIN_BATCH_PATH, index=False)
    ab_holdout.to_csv(AB_HOLDOUT_PATH, index=False)

    logger.info(
        "Prepared zero-overlap seasonal splits: ref_train=%d (pos=%.2f%%), "
        "no_drift=%d (pos=%.2f%%), drift_train=%d (pos=%.2f%%), ab_holdout=%d (pos=%.2f%%)",
        len(ref_train),
        ref_train[TARGET_COL].mean() * 100,
        len(no_drift),
        no_drift[TARGET_COL].mean() * 100,
        len(drift_train),
        drift_train[TARGET_COL].mean() * 100,
        len(ab_holdout),
        ab_holdout[TARGET_COL].mean() * 100,
    )
    return outputs


if __name__ == "__main__":
    prepare_seasonal_splits()
