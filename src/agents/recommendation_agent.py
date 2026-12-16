"""Agent 6: Recommendation Agent."""

from __future__ import annotations

from typing import Any

from src.services.llm_service import generate_grounded_narrative


def run_recommendation_agent(
    input_record: dict[str, Any],
    sleep_analysis: dict[str, Any],
    lifestyle_analysis: dict[str, Any],
    cognitive_integration: dict[str, Any],
) -> dict[str, Any]:
    """Generate educational sleep and lifestyle recommendations grounded in agent outputs."""
    recommendations: list[str] = []
    supporting: list[str] = []

    sh = input_record.get("Sleep_Hours")
    sq = input_record.get("Sleep_Quality_Score")
    ds = input_record.get("Daytime_Sleepiness")
    caf = input_record.get("Caffeine_Intake")
    act = input_record.get("Physical_Activity_Level")
    st = input_record.get("Stress_Level")

    if sh is not None and float(sh) < 7.0:
        recommendations.append(
            "Pertimbangkan menjaga jadwal tidur konsisten agar durasi tidur mendekati 7-8 jam per malam."
        )
        supporting.append(f"Sleep_Hours = {float(sh):.2f} jam.")

    if sq is not None and float(sq) > 5.0:
        recommendations.append(
            "Terapkan kebersihan tidur (sleep hygiene): kurangi paparan layar sebelum tidur dan jaga kamar tetap tenang/gelap."
        )
        supporting.append(f"Sleep_Quality_Score = {float(sq):.1f} (>5 pada skala PSQI-aligned).")

    if ds is not None and float(ds) > 10.0:
        recommendations.append(
            "Perhatikan jeda istirahat singkat dan evaluasi kecukupan tidur malam bila kantuk siang hari terasa mengganggu."
        )
        supporting.append(f"Daytime_Sleepiness = {float(ds):.1f} (>10 pada skala ESS-aligned).")

    if caf is not None and float(caf) >= 3:
        recommendations.append(
            "Batasi konsumsi kafein terutama pada sore/malam hari agar tidak mengganggu kualitas tidur."
        )
        supporting.append(f"Caffeine_Intake = {float(caf):.0f}.")

    if act is not None and float(act) < 4:
        recommendations.append(
            "Tingkatkan aktivitas fisik ringan-sedang secara bertahap pada pagi atau siang hari."
        )
        supporting.append(f"Physical_Activity_Level = {float(act):.1f}/10.")

    if st is not None and float(st) > 13:
        recommendations.append(
            "Sisipkan teknik relaksasi atau manajemen stres harian (mis. pernapasan teratur) sebelum waktu tidur."
        )
        supporting.append(f"Stress_Level = {float(st):.1f}.")

    if not recommendations:
        recommendations.append(
            "Pertahankan kebiasaan tidur teratur, aktivitas fisik seimbang, dan pemantauan kondisi harian secara berkala."
        )

    evidence = cognitive_integration.get("evidence_strength", "terbatas_eksploratif")
    fallback_summary = (
        f"Ringkasan edukatif SleepMind (kekuatan bukti: {evidence}). "
        + " ".join(cognitive_integration.get("cross_domain_observations", [])[:3])
    )

    system_prompt = (
        "Anda adalah asisten edukasi kesehatan tidur SleepMind. "
        "Ringkas temuan agent secara objektif dalam Bahasa Indonesia yang jelas. "
        "DILARANG mengarang angka baru, DILARANG mendiagnosis penyakit/gangguan tidur, "
        "dan DILARANG mengklaim sebab-akibat."
    )
    user_prompt = (
        f"Observasi integrasi: {cognitive_integration.get('cross_domain_observations')}\n"
        f"Rekomendasi terstruktur: {recommendations}\n"
        f"Data pendukung: {supporting}\n"
        "Buat ringkasan 2-3 kalimat yang akurat."
    )

    summary_text, gen_mode = generate_grounded_narrative(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        fallback_text=fallback_summary,
    )

    return {
        "summary": summary_text,
        "generation_mode": gen_mode,
        "recommendations": recommendations,
        "supporting_observations": supporting,
        "safety_note": (
            "Informasi ini bersifat edukatif berdasarkan pola data observasional (n=60) dan "
            "bukan merupakan diagnosis medis, saran pengobatan, atau penilaian kelayakan kerja/berkendara."
        ),
    }
