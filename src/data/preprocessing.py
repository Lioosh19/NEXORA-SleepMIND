"""Feature/target separation and preprocessing pipeline for SleepMind."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NON_COGNITIVE_FEATURES: list[str] = [
    "Sleep_Hours",
    "Sleep_Quality_Score",
    "Daytime_Sleepiness",
    "Caffeine_Intake",
    "Physical_Activity_Level",
    "Stress_Level",
    "Emotion_Regulation_Score",
    "Age",
    "Gender",
    "BMI",
]

COGNITIVE_TARGET_COLUMNS: list[str] = [
    "N_Back_Accuracy",
    "Stroop_Task_Reaction_Time",
    "PVT_Reaction_Time",
]

IDENTIFIER_COLUMNS: list[str] = ["Participant_ID"]


def get_available_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_features, categorical_features) present in df, excluding IDs and targets."""
    available = [
        c
        for c in NON_COGNITIVE_FEATURES
        if c in df.columns and c not in IDENTIFIER_COLUMNS and c not in COGNITIVE_TARGET_COLUMNS
    ]
    cat_cols = [c for c in available if not pd.api.types.is_numeric_dtype(df[c])]
    num_cols = [c for c in available if c not in cat_cols]
    return num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build a leakage-safe sklearn ColumnTransformer (fit only inside CV/train)."""
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
