"""Prediction helpers for SleepMind agents and dashboard."""

from __future__ import annotations

import json
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import get_settings


@lru_cache(maxsize=1)
def load_training_summary(models_dir: Path | None = None) -> dict[str, Any]:
    """Load saved training summary JSON if available."""
    resolved = models_dir or get_settings().models_dir
    summary_path = resolved / "training_summary.json"
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _load_pickle(path_str: str) -> Any:
    with Path(path_str).open("rb") as f:
        return pickle.load(f)


def predict_cognitive_target(
    record: dict[str, Any],
    target: str,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Predict a single cognitive target from non-cognitive features in record."""
    summary = load_training_summary(models_dir)
    target_info = summary.get("targets", {}).get(target)
    if not target_info:
        return {
            "available": False,
            "target": target,
            "reason": "Model untuk target ini belum dilatih.",
        }

    model_file = Path(target_info["model_file"])
    if not model_file.exists():
        return {
            "available": False,
            "target": target,
            "reason": f"File model tidak ditemukan: {model_file}",
        }

    features = target_info["features"]
    row = {feat: record.get(feat) for feat in features}
    X_input = pd.DataFrame([row])

    pipe = _load_pickle(str(model_file))
    pred_value = round(float(pipe.predict(X_input)[0]), 4)

    return {
        "available": True,
        "target": target,
        "predicted_value": pred_value,
        "deployed_model": target_info["deployed_model"],
        "beats_baseline": target_info["beats_baseline"],
        "status": target_info["status"],
        "evaluation_metrics": target_info["best_non_dummy_metrics"],
        "baseline_metrics": target_info["baseline_metrics"],
        "limitation_note": target_info["limitation_note"],
    }


def predict_sleep_lifestyle_cluster(
    record: dict[str, Any],
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Assign a sleep-lifestyle cluster using the trained KMeans pipeline."""
    summary = load_training_summary(models_dir)
    cluster_info = summary.get("clustering")
    if not cluster_info:
        return {"available": False, "reason": "Model klasterisasi belum dilatih."}

    model_file = Path(cluster_info["model_file"])
    if not model_file.exists():
        return {"available": False, "reason": f"File klasterisasi tidak ditemukan: {model_file}"}

    features = cluster_info["features"]
    row = {feat: record.get(feat) for feat in features}
    X_input = pd.DataFrame([row])

    pipe = _load_pickle(str(model_file))
    cluster_id = str(int(pipe.predict(X_input)[0]))

    return {
        "available": True,
        "cluster_id": cluster_id,
        "algorithm": cluster_info["algorithm"],
        "silhouette_score": cluster_info["silhouette_score"],
        "cluster_centroid": cluster_info["cluster_centroids"].get(cluster_id, {}),
        "cluster_size": cluster_info["cluster_sizes"].get(cluster_id, 0),
    }
