"""Model evaluation helpers for SleepMind (Tahap 3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.data.preprocessing import build_preprocessor
from src.utils.metrics import compute_regression_metrics


def evaluate_regressor_cv(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    n_splits: int = 5,
) -> dict[str, Any]:
    """Evaluate a regression pipeline with K-Fold CV and return metrics + OOF predictions."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(num_cols, cat_cols)),
            ("model", clone(estimator)),
        ]
    )
    oof_preds = cross_val_predict(pipe, X, y, cv=cv)
    metrics = compute_regression_metrics(y.to_numpy(dtype=float), oof_preds)

    fold_maes: list[float] = []
    for _, test_idx in cv.split(X):
        y_fold = y.iloc[test_idx].to_numpy(dtype=float)
        p_fold = oof_preds[test_idx]
        fold_maes.append(float(np.mean(np.abs(y_fold - p_fold))))

    metrics["mae_std"] = round(float(np.std(fold_maes, ddof=1)), 4)
    return {
        "metrics": metrics,
        "y_true": [round(float(v), 4) for v in y.to_numpy(dtype=float)],
        "y_pred_oof": [round(float(v), 4) for v in oof_preds],
    }


def select_best_kmeans(
    X: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    k_candidates: tuple[int, ...] = (2, 3, 4),
) -> dict[str, Any]:
    """Evaluate KMeans clustering across k candidates using silhouette score."""
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_proc = preprocessor.fit_transform(X)

    best_k = k_candidates[0]
    best_score = -1.0
    scores_by_k: dict[int, float] = {}

    for k in k_candidates:
        if k >= len(X):
            continue
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_proc)
        sil = float(silhouette_score(X_proc, labels))
        scores_by_k[k] = round(sil, 4)
        if sil > best_score:
            best_score = sil
            best_k = k

    return {
        "best_k": best_k,
        "best_silhouette": round(best_score, 4),
        "scores_by_k": scores_by_k,
    }
