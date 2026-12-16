"""Tests for dataset loading and Tahap 1 audit validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.loader import load_dataset
from src.data.validator import DOCUMENTED_COLUMNS, audit_dataset


def test_load_actual_dataset() -> None:
    df, path = load_dataset()
    assert path.exists()
    assert df.shape[0] > 0
    assert df.shape[1] >= 13


def test_audit_actual_dataset() -> None:
    df, path = load_dataset()
    report = audit_dataset(df, path)
    assert report.n_rows == len(df)
    assert report.n_cols == len(df.columns)
    assert report.duplicate_rows == 0
    assert all(v == 0 for v in report.missing_values.values())
    assert len(report.missing_documented_columns) == 0


def test_audit_warns_on_missing_columns() -> None:
    df = pd.DataFrame({"Sleep_Hours": [6.0, 7.5], "Age": [22, 25]})
    report = audit_dataset(df, "partial.csv")
    assert "N_Back_Accuracy" in report.missing_documented_columns
    assert len(report.missing_documented_columns) == len(DOCUMENTED_COLUMNS) - 2
    assert any("tidak ditemukan" in w for w in report.warnings)


def test_load_dataset_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset("data/raw/does_not_exist_12345.csv")
