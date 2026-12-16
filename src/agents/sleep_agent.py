"""Agent 1: Sleep Pattern Analyst."""

from __future__ import annotations

from typing import Any


def run_sleep_agent(input_record: dict[str, Any]) -> dict[str, Any]:
    """Analyze Sleep_Hours, Sleep_Quality_Score (PSQI-aligned), and Daytime_Sleepiness (ESS-aligned)."""
    sleep_hours = input_record.get("Sleep_Hours")
    sleep_quality = input_record.get("Sleep_Quality_Score")
    daytime_sleepiness = input_record.get("Daytime_Sleepiness")

    observations: list[str] = []
    flags: list[str] = []

    duration_band = "tidak_tersedia"
    if sleep_hours is None:
        flags.append("Sleep_Hours tidak tersedia.")
    else:
        sh = float(sleep_hours)
        if sh < 0 or sh > 24:
            flags.append(f"Sleep_Hours ({sh}) di luar rentang wajar 0-24 jam.")
        if sh < 6.0:
            duration_band = "durasi_pendek (<6 jam)"
            observations.append(f"Durasi tidur tercatat {sh:.2f} jam/malam (di bawah rekomendasi umum 7-9 jam dewasa).")
        elif sh <= 9.0:
            duration_band = "durasi_cukup (6-9 jam)"
            observations.append(f"Durasi tidur tercatat {sh:.2f} jam/malam (berada dalam rentang umum).")
        else:
            duration_band = "durasi_panjang (>9 jam)"
            observations.append(f"Durasi tidur tercatat {sh:.2f} jam/malam (di atas 9 jam).")

    quality_band = "tidak_tersedia"
    if sleep_quality is None:
        flags.append("Sleep_Quality_Score tidak tersedia.")
    else:
        sq = float(sleep_quality)
        # Mengacu pada konvensi PSQI (0-21): skor lebih tinggi = kualitas tidur lebih buruk (>5 buruk)
        if sq <= 5:
            quality_band = "kualitas_baik (PSQI-aligned <=5)"
            observations.append(f"Sleep_Quality_Score = {sq:.1f} (mengindikasikan kualitas tidur baik menurut ambang PSQI <=5).")
        else:
            quality_band = "kualitas_perlu_perhatian (PSQI-aligned >5)"
            observations.append(f"Sleep_Quality_Score = {sq:.1f} (di atas ambang PSQI >5, mengindikasikan kualitas tidur kurang optimal).")

    sleepiness_band = "tidak_tersedia"
    if daytime_sleepiness is None:
        flags.append("Daytime_Sleepiness tidak tersedia.")
    else:
        ds = float(daytime_sleepiness)
        # Mengacu pada Epworth Sleepiness Scale (0-24): >10 kantuk siang meningkat
        if ds <= 10:
            sleepiness_band = "kantuk_normal (ESS-aligned <=10)"
            observations.append(f"Daytime_Sleepiness = {ds:.1f} (dalam rentang normal ESS <=10).")
        else:
            sleepiness_band = "kantuk_meningkat (ESS-aligned >10)"
            observations.append(f"Daytime_Sleepiness = {ds:.1f} (di atas ambang ESS >10, mengindikasikan kantuk siang hari meningkat).")

    return {
        "sleep_profile": {
            "Sleep_Hours": sleep_hours,
            "Sleep_Quality_Score": sleep_quality,
            "Daytime_Sleepiness": daytime_sleepiness,
            "duration_band": duration_band,
            "quality_band": quality_band,
            "sleepiness_band": sleepiness_band,
        },
        "sleep_observations": observations,
        "data_quality_flags": flags,
        "limitations": [
            "Interpretasi Sleep_Quality_Score (PSQI) dan Daytime_Sleepiness (ESS) mengacu pada skala standar literatur; instrumen asli dataset tidak terverifikasi eksplisit.",
            "Hasil ini bukan diagnosis gangguan tidur (seperti insomnia atau sleep apnea).",
        ],
    }
