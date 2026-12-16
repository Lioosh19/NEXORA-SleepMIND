"""CLI runner for Tahap 3: Train & evaluate SleepMind ML models."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.train import train_all_models
from src.utils.logging_config import setup_logging


def main() -> None:
    setup_logging()
    summary = train_all_models()
    print("=== HASIL TRAINING MODEL ML (TAHAP 3) ===")
    for target, info in summary["targets"].items():
        print(f"\nTarget: {target}")
        print(f"  Deployed model : {info['deployed_model']} ({info['status']})")
        print(f"  Baseline MAE   : {info['baseline_metrics']['mae']} | RMSE: {info['baseline_metrics']['rmse']}")
        print(
            f"  Best Non-Dummy : {info['best_non_dummy_model']} -> "
            f"MAE={info['best_non_dummy_metrics']['mae']}, "
            f"RMSE={info['best_non_dummy_metrics']['rmse']}, "
            f"R2={info['best_non_dummy_metrics']['r2']}"
        )
        print(f"  Catatan        : {info['limitation_note']}")

    cl = summary.get("clustering", {})
    if cl:
        print(f"\nKlasterisasi: {cl['algorithm']} | Silhouette={cl['silhouette_score']}")
        print(f"  Ukuran klaster: {cl['cluster_sizes']}")


if __name__ == "__main__":
    main()
