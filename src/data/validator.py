"""Dataset audit and schema validation for SleepMind (Tahap 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DOCUMENTED_COLUMNS: dict[str, str] = {
    "Participant_ID": "identifier",
    "Sleep_Hours": "sleep_feature",
    "Sleep_Quality_Score": "sleep_feature",
    "Daytime_Sleepiness": "sleep_feature",
    "Stroop_Task_Reaction_Time": "cognitive_indicator",
    "N_Back_Accuracy": "cognitive_indicator",
    "Emotion_Regulation_Score": "supporting_indicator",
    "PVT_Reaction_Time": "cognitive_indicator",
    "Age": "context_variable",
    "Gender": "context_variable",
    "BMI": "context_variable",
    "Caffeine_Intake": "lifestyle_factor",
    "Physical_Activity_Level": "lifestyle_factor",
    "Stress_Level": "psychological_factor",
}

PLAUSIBILITY_RULES: dict[str, tuple[float, float]] = {
    "Sleep_Hours": (0.0, 24.0),
    "Age": (1.0, 120.0),
    "BMI": (10.0, 80.0),
    "N_Back_Accuracy": (0.0, 100.0),
    "Stroop_Task_Reaction_Time": (0.0, 60000.0),
    "PVT_Reaction_Time": (0.0, 60000.0),
}


@dataclass
class AuditReport:
    """Structured dataset audit report."""

    file_name: str
    n_rows: int
    n_cols: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    duplicate_rows: int
    numeric_summary: dict[str, dict[str, float]]
    categorical_summary: dict[str, dict[str, Any]]
    outliers_iqr: dict[str, dict[str, Any]]
    plausibility_flags: list[str]
    identifier_leakage_notes: list[str]
    missing_documented_columns: list[str]
    extra_columns: list[str]
    warnings: list[str] = field(default_factory=list)


def _compute_numeric_summary(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        series = df[col].dropna()
        if series.empty:
            continue
        summary[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
        }
    return summary


def _compute_categorical_summary(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    cat_cols = df.select_dtypes(include=["object", "category", "string", "bool"]).columns
    for col in cat_cols:
        series = df[col].dropna()
        counts = series.value_counts().to_dict()
        summary[col] = {
            "n_unique": int(series.nunique()),
            "distribution": {str(k): int(v) for k, v in counts.items()},
        }
    return summary


def _detect_iqr_outliers(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    outliers: dict[str, dict[str, Any]] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        if col == "Participant_ID":
            continue
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (series < lower) | (series > upper)
        count = int(mask.sum())
        if count > 0:
            outliers[col] = {
                "count": count,
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
                "values": [float(v) for v in series[mask].tolist()],
            }
    return outliers


def _check_plausibility(df: pd.DataFrame) -> list[str]:
    flags: list[str] = []
    for col, (low, high) in PLAUSIBILITY_RULES.items():
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        series = df[col].dropna()
        bad = series[(series < low) | (series > high)]
        if not bad.empty:
            flags.append(
                f"Kolom '{col}' memiliki {len(bad)} nilai di luar rentang wajar [{low}, {high}]: "
                f"min={bad.min():.4f}, max={bad.max():.4f}"
            )
    return flags


def _check_identifiers_and_leakage(df: pd.DataFrame) -> list[str]:
    notes: list[str] = []
    if "Participant_ID" in df.columns:
        n_unique = df["Participant_ID"].nunique(dropna=True)
        notes.append(
            f"'Participant_ID' ditemukan ({n_unique} nilai unik dari {len(df)} baris). "
            "Wajib dikecualikan dari fitur model ML."
        )
    else:
        notes.append(
            "'Participant_ID' tidak ditemukan di file aktual (konsisten dengan varian 13-fitur)."
        )

    for col in df.columns:
        if col != "Participant_ID" and df[col].nunique(dropna=True) == len(df) and df[col].dtype == object:
            notes.append(f"Kolom '{col}' memiliki nilai unik di setiap baris; periksa apakah identifier.")
    return notes


def audit_dataset(df: pd.DataFrame, file_path: Path | str) -> AuditReport:
    """Run full Section 3.3 dataset audit on a loaded DataFrame."""
    actual_cols = df.columns.tolist()
    missing_doc = [c for c in DOCUMENTED_COLUMNS if c not in actual_cols]
    extra_cols = [c for c in actual_cols if c not in DOCUMENTED_COLUMNS]

    warnings: list[str] = []
    if missing_doc:
        warnings.append(
            f"Kolom terdokumentasi tidak ditemukan: {', '.join(missing_doc)}. "
            "Sistem tidak akan membuat kolom palsu."
        )
    if len(df) < 100:
        warnings.append(
            f"Ukuran sampel kecil ({len(df)} baris). Risiko overfitting tinggi; "
            "gunakan cross-validation dan hindari klaim generalisasi kuat."
        )

    return AuditReport(
        file_name=Path(file_path).name,
        n_rows=int(df.shape[0]),
        n_cols=int(df.shape[1]),
        columns=actual_cols,
        dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
        missing_values={col: int(df[col].isna().sum()) for col in actual_cols},
        duplicate_rows=int(df.duplicated().sum()),
        numeric_summary=_compute_numeric_summary(df),
        categorical_summary=_compute_categorical_summary(df),
        outliers_iqr=_detect_iqr_outliers(df),
        plausibility_flags=_check_plausibility(df),
        identifier_leakage_notes=_check_identifiers_and_leakage(df),
        missing_documented_columns=missing_doc,
        extra_columns=extra_cols,
        warnings=warnings,
    )
