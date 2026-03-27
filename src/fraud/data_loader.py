"""Data loading and preprocessing for credit card fraud detection.

Handles downloading the dataset from a public mirror, cleaning,
and feature scaling to prepare data for modelling.
"""

import logging
import sys
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from infra.config import DATA_DIR, DATASET_PATH, DATASET_URL

logger = logging.getLogger(__name__)


def download_dataset(url: str = DATASET_URL, dest: Path = DATASET_PATH) -> Path:
    """Download the credit-card fraud CSV if it is not already present.

    Args:
        url: Remote URL to fetch the CSV from.
        dest: Local path where the file will be saved.

    Returns:
        Path to the downloaded (or already-existing) file.

    Raises:
        RuntimeError: If the download fails and the file is not on disk.
    """
    if dest.exists():
        logger.info("Dataset already exists at %s — skipping download.", dest)
        return dest

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading dataset from %s …", url)

    try:
        urlretrieve(url, dest)
        logger.info("Saved dataset to %s (%.1f MB).", dest, dest.stat().st_size / 1e6)
    except Exception as exc:
        msg = (
            f"Automatic download failed: {exc}\n\n"
            "Please download the dataset manually from Kaggle:\n"
            "  1. Visit https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "  2. Download 'creditcard.csv'\n"
            f"  3. Place it at {dest}\n"
        )
        if dest.exists():
            logger.warning(msg)
        else:
            raise RuntimeError(msg) from exc

    return dest


def load_and_clean(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the CSV, drop the ``Time`` column, and standard-scale ``Amount``.

    The dataset is highly imbalanced (~0.17 % fraud).  This function
    intentionally does **not** resample — that responsibility belongs
    to the training step so that test data remains untouched.

    Args:
        path: Path to the raw ``creditcard.csv``.

    Returns:
        Cleaned ``DataFrame`` ready for train/test splitting.
    """
    logger.info("Loading dataset from %s …", path)
    df = pd.read_csv(path)
    logger.info(
        "Raw shape: %s | Fraud ratio: %.4f %%",
        df.shape,
        df["Class"].mean() * 100,
    )

    if "Time" in df.columns:
        df = df.drop(columns=["Time"])
        logger.info("Dropped 'Time' column.")

    scaler = StandardScaler()
    df["Amount"] = scaler.fit_transform(df[["Amount"]])
    logger.info("Scaled 'Amount' with StandardScaler.")

    null_count = int(df.isnull().sum().sum())
    if null_count > 0:
        df = df.dropna()
        logger.warning("Dropped %d rows containing NaN values.", null_count)

    logger.info("Clean shape: %s", df.shape)
    return df
