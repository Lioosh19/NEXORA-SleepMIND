"""Agent 3: Attention & Alertness Analyst (Stroop & PVT)."""

from __future__ import annotations

from typing import Any

from src.models.predict import predict_cognitive_target

DATASET_STROOP_MEAN = 3.2450
DATASET_PVT_MEAN = 332.5390


def run_attention_agent(input_record: dict[str, Any]) -> dict[str, Any]:
    """Assess Stroop_Task_Reaction_Time and PVT_Reaction_Time (actual + ML prediction)."""
    actual_stroop = input_record.get("Stroop_Task_Reaction_Time")
    actual_pvt = input_record.get("PVT_Reaction_Time")

    stroop_pred = predict_cognitive_target(input_record, "Stroop_Task_Reaction_Time")
    pvt_pred = predict_cognitive_target(input_record, "PVT_Reaction_Time")

    if actual_stroop is not None:
        val = float(actual_stroop)
        rel = "lebih cepat dari rata-rata sampel" if val < DATASET_STROOP_MEAN else "lebih lambat/sama dengan rata-rata sampel"
        attention_text = f"Pengukuran aktual Stroop_Task_Reaction_Time = {val:.2f} ({rel}, mean sampel={DATASET_STROOP_MEAN:.2f})."
    else:
        attention_text = "Pengukuran aktual Stroop_Task_Reaction_Time tidak tersedia; menggunakan estimasi model eksploratif."

    if actual_pvt is not None:
        val = float(actual_pvt)
        rel = "lebih cepat dari rata-rata sampel" if val < DATASET_PVT_MEAN else "lebih lambat/sama dengan rata-rata sampel"
        alertness_text = f"Pengukuran aktual PVT_Reaction_Time = {val:.2f} ({rel}, mean sampel={DATASET_PVT_MEAN:.2f})."
    else:
        alertness_text = "Pengukuran aktual PVT_Reaction_Time tidak tersedia; menggunakan estimasi model eksploratif."

    return {
        "attention_assessment": {
            "actual_measurement": actual_stroop,
            "dataset_mean_reference": DATASET_STROOP_MEAN,
            "interpretation": attention_text,
        },
        "alertness_assessment": {
            "actual_measurement": actual_pvt,
            "dataset_mean_reference": DATASET_PVT_MEAN,
            "interpretation": alertness_text,
        },
        "model_prediction": {
            "Stroop_Task_Reaction_Time": stroop_pred,
            "PVT_Reaction_Time": pvt_pred,
        },
        "evaluation_metrics": {
            "Stroop_Task_Reaction_Time": stroop_pred.get("evaluation_metrics", {}),
            "PVT_Reaction_Time": pvt_pred.get("evaluation_metrics", {}),
        },
        "limitations": [
            "Nilai prediksi model ML terpisah dari pengukuran aktual dan tidak boleh dianggap sebagai hasil tes laboratorium.",
            "Pada sampel n=60, model regresi belum mengungguli baseline DummyMean secara konsisten sehingga bersifat eksploratif.",
        ],
    }
