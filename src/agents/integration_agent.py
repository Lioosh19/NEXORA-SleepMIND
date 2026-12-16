"""Agent 5: Cognitive Integration Analyst."""

from __future__ import annotations

from typing import Any

from src.models.predict import predict_sleep_lifestyle_cluster


def run_integration_agent(
    input_record: dict[str, Any],
    sleep_analysis: dict[str, Any],
    lifestyle_analysis: dict[str, Any],
    attention_analysis: dict[str, Any],
    memory_analysis: dict[str, Any],
    retry_count: int = 0,
) -> dict[str, Any]:
    """Integrate outputs of Agents 1-4 with context variables and cluster profile."""
    follow_up_requests: list[str] = []

    if not sleep_analysis:
        follow_up_requests.append("recheck_sleep")
    if not lifestyle_analysis:
        follow_up_requests.append("recheck_lifestyle")
    if not attention_analysis:
        follow_up_requests.append("recheck_attention")
    if not memory_analysis:
        follow_up_requests.append("recheck_memory")

    # Check if sleep profile has quality flags while retry_count == 0 (demonstrates controlled re-check)
    sleep_flags = sleep_analysis.get("data_quality_flags", []) if sleep_analysis else []

    cluster_info = predict_sleep_lifestyle_cluster(input_record)

    context = {
        "Age": input_record.get("Age"),
        "Gender": input_record.get("Gender"),
        "BMI": input_record.get("BMI"),
    }

    has_actual_cog = any(
        input_record.get(k) is not None
        for k in ("Stroop_Task_Reaction_Time", "PVT_Reaction_Time", "N_Back_Accuracy")
    )
    evidence_strength = (
        "sedang_berbasis_pengukuran_aktual"
        if has_actual_cog and not sleep_flags
        else "terbatas_eksploratif"
    )

    cross_obs: list[str] = []
    if sleep_analysis:
        sp = sleep_analysis.get("sleep_profile", {})
        cross_obs.append(
            f"Profil tidur: {sp.get('duration_band')}, {sp.get('quality_band')}, {sp.get('sleepiness_band')}."
        )
    if lifestyle_analysis:
        pc = lifestyle_analysis.get("psychological_context", {})
        cross_obs.append(f"Konteks stres: {pc.get('stress_band')}.")
    if cluster_info.get("available"):
        cross_obs.append(
            f"Klaster tidur-gaya hidup (AI clustering {cluster_info.get('algorithm')}): "
            f"Klaster {cluster_info.get('cluster_id')} (n={cluster_info.get('cluster_size')}, "
            f"silhouette={cluster_info.get('silhouette_score')})."
        )
    if attention_analysis:
        cross_obs.append(attention_analysis["attention_assessment"]["interpretation"])
        cross_obs.append(attention_analysis["alertness_assessment"]["interpretation"])
    if memory_analysis:
        cross_obs.append(memory_analysis["working_memory_assessment"]["interpretation"])

    if retry_count > 0:
        cross_obs.append(f"Analisis ulang telah dijalankan (retry_count={retry_count}).")

    return {
        "integrated_cognitive_profile": {
            "demographics_context": context,
            "sleep_lifestyle_cluster": cluster_info,
            "has_actual_cognitive_scores": has_actual_cog,
            "sleep_data_flags": sleep_flags,
        },
        "cross_domain_observations": cross_obs,
        "evidence_strength": evidence_strength,
        "follow_up_requests": follow_up_requests,
        "limitations": [
            "Integrasi membedakan pengukuran aktual, prediksi model ML, dan interpretasi pola asosiatif.",
            "Sampel referensi hanya 60 partisipan sehingga tidak dapat digeneralisasikan ke populasi umum.",
        ],
    }
