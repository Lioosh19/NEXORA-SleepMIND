"""Dataset loader for SleepMind."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_RAW_DIR = Path("data/raw")


def find_dataset_file(raw_dir: Path | str = DEFAULT_RAW_DIR) -> Optional[Path]:
    """Find the first CSV file in the raw data directory."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return None
    csv_files = sorted(raw_path.glob("*.csv"))
    return csv_files[0] if csv_files else None


def load_dataset(file_path: Optional[Path | str] = None) -> tuple[pd.DataFrame, Path]:
    """Load dataset CSV from explicit path or default raw directory.

    Raises:
        FileNotFoundError: If no CSV file is found.
        ValueError: If the CSV file is empty or cannot be parsed.
    """
    resolved_path: Optional[Path]
    if file_path is not None:
        resolved_path = Path(file_path)
    else:
        resolved_path = find_dataset_file()

    if resolved_path is None or not resolved_path.exists():
        raise FileNotFoundError(
            "Dataset CSV tidak ditemukan. Letakkan file CSV di folder data/raw/ "
            "atau tentukan path secara eksplisit."
        )

    df = pd.read_csv(resolved_path)
    if df.empty:
        raise ValueError(f"File dataset '{resolved_path}' kosong (0 baris).")

    logger.info("Loaded dataset '%s' with shape %s", resolved_path, df.shape)
    return df, resolved_path
