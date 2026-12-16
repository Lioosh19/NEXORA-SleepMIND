"""CLI runner for Tahap 2: Exploratory Data Analysis & Target Feasibility Check."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.eda import COGNITIVE_TARGETS, run_eda
from src.data.loader import load_dataset


def evaluate_candidate_targets(df: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Compare baseline vs simple regressors on the 3 cognitive targets without leakage."""
    feature_cols = [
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
    X = df[feature_cols]
    num_cols = [c for c in feature_cols if c != "Gender"]
    cat_cols = ["Gender"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols),
        ]
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    models = {
        "DummyMean": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=10)": Ridge(alpha=10.0),
        "RandomForest(max_depth=3)": RandomForestRegressor(
            n_estimators=100, max_depth=3, random_state=42
        ),
    }

    results: dict[str, dict[str, dict[str, float]]] = {}
    for target in COGNITIVE_TARGETS:
        y = df[target]
        results[target] = {}
        for name, est in models.items():
            pipe = Pipeline([("prep", preprocessor), ("model", est)])
            scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
            results[target][name] = {
                "mae_mean": round(float(-np.mean(scores["test_mae"])), 4),
                "rmse_mean": round(float(-np.mean(scores["test_rmse"])), 4),
                "r2_mean": round(float(np.mean(scores["test_r2"])), 4),
            }
    return results


def main() -> None:
    df, path = load_dataset()
    eda = run_eda(df)
    target_eval = evaluate_candidate_targets(df)

    print(f"=== HASIL EDA (TAHAP 2) - {path.name} (n={eda.n_rows}) ===")
    print("\n--- Korelasi Internal Variabel Tidur ---")
    for k, v in eda.sleep_internal_correlations.items():
        print(f"  {k}: r = {v:+.4f}")

    print("\n--- Korelasi Fitur Non-Kognitif terhadap 3 Kandidat Target ---")
    for target, corrs in eda.target_correlations.items():
        print(f"  Target: {target}")
        for feat, val in corrs.items():
            print(f"    - {feat}: r = {val:+.4f}")

    print("\n--- Benchmark Awal 5-Fold CV (Tanpa Leakage Antar-Tes Kognitif) ---")
    for target, model_res in target_eval.items():
        print(f"  Target: {target}")
        for mname, metrics in model_res.items():
            print(
                f"    - {mname:26s} | MAE={metrics['mae_mean']:.4f} | "
                f"RMSE={metrics['rmse_mean']:.4f} | R2={metrics['r2_mean']:+.4f}"
            )

    out_dir = ROOT_DIR / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "eda_report.json"
    out_file.write_text(
        json.dumps({"eda": asdict(eda), "target_benchmark": target_eval}, indent=2),
        encoding="utf-8",
    )
    print(f"\nLaporan EDA disimpan ke: {out_file}")


if __name__ == "__main__":
    main()

