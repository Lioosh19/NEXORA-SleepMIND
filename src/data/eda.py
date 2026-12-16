"""Exploratory Data Analysis (Tahap 2) for SleepMind."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SLEEP_COLS = ["Sleep_Hours", "Sleep_Quality_Score", "Daytime_Sleepiness"]
LIFESTYLE_PSYCH_COLS = [
    "Caffeine_Intake",
    "Physical_Activity_Level",
    "Stress_Level",
    "Emotion_Regulation_Score",
]
CONTEXT_NUMERIC_COLS = ["Age", "BMI"]
COGNITIVE_TARGETS = [
    "N_Back_Accuracy",
    "Stroop_Task_Reaction_Time",
    "PVT_Reaction_Time",
]


@dataclass
class EDAReport:
    """Structured EDA summary."""

    n_rows: int
    correlation_matrix: dict[str, dict[str, float]]
    target_correlations: dict[str, dict[str, float]]
    sleep_internal_correlations: dict[str, float]
    gender_group_means: dict[str, dict[str, float]]
    notes: list[str]


def run_eda(df: pd.DataFrame) -> EDAReport:
    """Compute correlation structure and group summaries without modifying data."""
    numeric_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c != "Participant_ID"
    ]
    corr_df = df[numeric_cols].corr(method="pearson").round(4)

    target_corrs: dict[str, dict[str, float]] = {}
    predictor_cols = [
        c for c in SLEEP_COLS + LIFESTYLE_PSYCH_COLS + CONTEXT_NUMERIC_COLS if c in corr_df.columns
    ]
    for target in COGNITIVE_TARGETS:
        if target in corr_df.columns:
            sorted_corrs = (
                corr_df.loc[predictor_cols, target]
                .sort_values(key=lambda s: s.abs(), ascending=False)
                .to_dict()
            )
            target_corrs[target] = {k: float(v) for k, v in sorted_corrs.items()}

    sleep_internal: dict[str, float] = {}
    if all(c in corr_df.columns for c in SLEEP_COLS):
        sleep_internal = {
            "Sleep_Hours_vs_Sleep_Quality_Score": float(
                corr_df.loc["Sleep_Hours", "Sleep_Quality_Score"]
            ),
            "Sleep_Hours_vs_Daytime_Sleepiness": float(
                corr_df.loc["Sleep_Hours", "Daytime_Sleepiness"]
            ),
            "Sleep_Quality_Score_vs_Daytime_Sleepiness": float(
                corr_df.loc["Sleep_Quality_Score", "Daytime_Sleepiness"]
            ),
        }

    gender_means: dict[str, dict[str, float]] = {}
    if "Gender" in df.columns:
        grouped = df.groupby("Gender")[COGNITIVE_TARGETS + SLEEP_COLS].mean().round(4)
        gender_means = {
            str(idx): {col: float(val) for col, val in row.items()}
            for idx, row in grouped.iterrows()
        }

    notes = [
        "Korelasi Pearson hanya mengukur asosiasi linear dan tidak membuktikan sebab-akibat.",
        "Dengan n=60, korelasi kecil (|r| < 0.25) berada di sekitar batas noise sampel.",
    ]

    return EDAReport(
        n_rows=int(len(df)),
        correlation_matrix={
            col: {k: float(v) for k, v in row.items()}
            for col, row in corr_df.to_dict().items()
        },
        target_correlations=target_corrs,
        sleep_internal_correlations=sleep_internal,
        gender_group_means=gender_means,
        notes=notes,
    )

