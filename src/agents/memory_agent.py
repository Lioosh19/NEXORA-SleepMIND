"""Agent 4: Working Memory Analyst (N-Back Accuracy)."""

from __future__ import annotations

from typing import Any

from src.models.predict import predict_cognitive_target

DATASET_NBACK_MEAN = 75.0058


def run_memory_agent(input_record: dict[str, Any]) -> dict[str, Any]:
    """Assess N_Back_Accuracy using actual measurement (if available) and ML prediction."""
    actual_nback = input_record.get("N_Back_Accuracy")
    nback_pred = predict_cognitive_target(input_record, "N_Back_Accuracy")

    if actual_nback is not None:
        val = float(actual_nback)
        rel = "di atas rata-rata sampel" if val >= DATASET_NBACK_MEAN else "di bawah rata-rata sampel"
        assessment_text = f"Pengukuran aktual N_Back_Accuracy = {val:.2f}% ({rel}, mean sampel={DATASET_NBACK_MEAN:.2f}%)."
    else:
        assessment_text = "Pengukuran aktual N_Back_Accuracy tidak tersedia; menggunakan estimasi model eksploratif."

    return {
        "working_memory_assessment": {
            "actual_measurement": actual_nback,
            "dataset_mean_reference": DATASET_NBACK_MEAN,
            "interpretation": assessment_text,
        },
        "model_prediction": {
            "N_Back_Accuracy": nback_pred,
        },
        "evaluation_metrics": nback_pred.get("evaluation_metrics", {}),
        "limitations": [
            "N-Back Accuracy hanya merepresentasikan satu indikator memori kerja, bukan kapasitas kognitif menyeluruh.",
            "Model regresi pada n=60 bersifat eksploratif karena belum melampaui baseline DummyMean.",
        ],
    }
