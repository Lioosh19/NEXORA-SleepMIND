"""Training pipeline for SleepMind (Tahap 3 - Opsi B + Clustering)."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from config.settings import get_settings
from src.data.loader import load_dataset
from src.data.preprocessing import (
    COGNITIVE_TARGET_COLUMNS,
    build_preprocessor,
    get_available_features,
)
from src.models.evaluate import evaluate_regressor_cv, select_best_kmeans

logger = logging.getLogger(__name__)


def train_all_models(
    df: pd.DataFrame | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate separate regressors per cognitive target plus KMeans clustering."""
    if df is None:
        df, _ = load_dataset()
    if models_dir is None:
        models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)

    num_cols, cat_cols = get_available_features(df)
    feature_cols = num_cols + cat_cols
    X = df[feature_cols]

    candidate_estimators = {
        "DummyMean": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=10)": Ridge(alpha=10.0),
        "RandomForest(max_depth=3)": RandomForestRegressor(
            n_estimators=100, max_depth=3, random_state=42
        ),
    }

    target_reports: dict[str, Any] = {}

    for target in COGNITIVE_TARGET_COLUMNS:
        if target not in df.columns:
            logger.warning("Target '%s' tidak ditemukan; dilewati.", target)
            continue

        y = df[target]
        eval_results: dict[str, Any] = {}
        for name, est in candidate_estimators.items():
            eval_results[name] = evaluate_regressor_cv(est, X, y, num_cols, cat_cols)

        baseline_mae = eval_results["DummyMean"]["metrics"]["mae"]
        baseline_rmse = eval_results["DummyMean"]["metrics"]["rmse"]

        non_dummy = {k: v for k, v in eval_results.items() if k != "DummyMean"}
        best_model_name = min(
            non_dummy, key=lambda k: non_dummy[k]["metrics"]["mae"]
        )
        best_eval = non_dummy[best_model_name]

        beats_baseline_mae = best_eval["metrics"]["mae"] < baseline_mae
        beats_baseline_rmse = best_eval["metrics"]["rmse"] < baseline_rmse
        is_reliable = bool(beats_baseline_mae and beats_baseline_rmse)

        selected_estimator = (
            candidate_estimators[best_model_name]
            if is_reliable
            else candidate_estimators["DummyMean"]
        )
        fitted_pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor(num_cols, cat_cols)),
                ("model", selected_estimator),
            ]
        )
        fitted_pipe.fit(X, y)

        model_path = models_dir / f"{target.lower()}_model.pkl"
        with model_path.open("wb") as f:
            pickle.dump(fitted_pipe, f)

        target_reports[target] = {
            "target": target,
            "n_samples": int(len(df)),
            "features": feature_cols,
            "validation_strategy": "5-Fold Cross-Validation (shuffle=True, random_state=42)",
            "baseline_metrics": eval_results["DummyMean"]["metrics"],
            "candidate_models": {
                k: v["metrics"] for k, v in eval_results.items()
            },
            "best_non_dummy_model": best_model_name,
            "best_non_dummy_metrics": best_eval["metrics"],
            "beats_baseline": is_reliable,
            "deployed_model": best_model_name if is_reliable else "DummyMean (fallback)",
            "status": (
                "valid_over_baseline"
                if is_reliable
                else "exploratory_fallback_descriptive"
            ),
            "oof_comparison": {
                "y_true": best_eval["y_true"],
                "y_pred": best_eval["y_pred_oof"],
            },
            "model_file": str(model_path),
            "limitation_note": (
                f"Sampel kecil (n={len(df)}). "
                + (
                    "Model mengungguli baseline pada CV."
                    if is_reliable
                    else "Model regresi tidak mengungguli baseline DummyMean secara konsisten; "
                    "prediksi bersifat eksploratif dan analisis utama memakai statistik deskriptif."
                )
            ),
        }

    # Unsupervised clustering on sleep & lifestyle features
    cluster_features = [
        c
        for c in [
            "Sleep_Hours",
            "Sleep_Quality_Score",
            "Daytime_Sleepiness",
            "Caffeine_Intake",
            "Physical_Activity_Level",
            "Stress_Level",
            "Emotion_Regulation_Score",
        ]
        if c in df.columns
    ]
    cluster_report: dict[str, Any] = {}
    if cluster_features:
        X_cluster = df[cluster_features]
        k_eval = select_best_kmeans(X_cluster, cluster_features, [])
        best_k = k_eval["best_k"]
        cluster_pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor(cluster_features, [])),
                ("model", KMeans(n_clusters=best_k, n_init=20, random_state=42)),
            ]
        )
        labels = cluster_pipe.fit_predict(X_cluster)
        cluster_df = df[cluster_features].copy()
        cluster_df["cluster"] = labels
        centroids = cluster_df.groupby("cluster")[cluster_features].mean().round(2).to_dict(orient="index")
        sizes = cluster_df["cluster"].value_counts().to_dict()

        cluster_path = models_dir / "sleep_lifestyle_kmeans.pkl"
        with cluster_path.open("wb") as f:
            pickle.dump(cluster_pipe, f)

        cluster_report = {
            "algorithm": f"KMeans(n_clusters={best_k})",
            "features": cluster_features,
            "silhouette_score": k_eval["best_silhouette"],
            "scores_by_k": k_eval["scores_by_k"],
            "cluster_sizes": {str(k): int(v) for k, v in sizes.items()},
            "cluster_centroids": {str(k): v for k, v in centroids.items()},
            "model_file": str(cluster_path),
        }

    summary = {
        "targets": target_reports,
        "clustering": cluster_report,
    }
    summary_path = models_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved training summary to %s", summary_path)
    return summary
