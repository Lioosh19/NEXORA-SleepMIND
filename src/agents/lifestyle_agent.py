"""Agent 2: Lifestyle & Psychological Analyst."""

from __future__ import annotations

from typing import Any


def run_lifestyle_agent(input_record: dict[str, Any]) -> dict[str, Any]:
    """Analyze Caffeine_Intake, Physical_Activity_Level, Stress_Level, and Emotion_Regulation_Score."""
    caffeine = input_record.get("Caffeine_Intake")
    activity = input_record.get("Physical_Activity_Level")
    stress = input_record.get("Stress_Level")
    emotion_reg = input_record.get("Emotion_Regulation_Score")

    patterns: list[str] = []

    if caffeine is not None:
        caf = float(caffeine)
        if caf >= 4:
            patterns.append(f"Konsumsi kafein tergolong tinggi ({caf:.0f} sajian/unit) yang berpotensi berasosiasi dengan gangguan tidur.")
        elif caf >= 1:
            patterns.append(f"Konsumsi kafein tercatat moderat ({caf:.0f} sajian/unit).")
        else:
            patterns.append("Tidak ada konsumsi kafein tercatat (0).")
    else:
        patterns.append("Data Caffeine_Intake tidak tersedia.")

    if activity is not None:
        act = float(activity)
        if act >= 6:
            patterns.append(f"Tingkat aktivitas fisik tergolong aktif ({act:.1f}/10).")
        elif act >= 3:
            patterns.append(f"Tingkat aktivitas fisik berada di tingkat menengah ({act:.1f}/10).")
        else:
            patterns.append(f"Tingkat aktivitas fisik tergolong rendah ({act:.1f}/10).")
    else:
        patterns.append("Data Physical_Activity_Level tidak tersedia.")

    stress_band = "tidak_tersedia"
    if stress is not None:
        st = float(stress)
        # PSS-10 (0-40): 0-13 rendah, 14-26 sedang, 27-40 tinggi
        if st <= 13:
            stress_band = "stres_rendah (PSS-aligned 0-13)"
        elif st <= 26:
            stress_band = "stres_sedang (PSS-aligned 14-26)"
        else:
            stress_band = "stres_tinggi (PSS-aligned 27-40)"
        patterns.append(f"Stress_Level = {st:.1f} ({stress_band}).")
    else:
        patterns.append("Data Stress_Level tidak tersedia.")

    if emotion_reg is not None:
        er = float(emotion_reg)
        patterns.append(f"Emotion_Regulation_Score tercatat sebesar {er:.1f} (rentang dataset 10-67).")
    else:
        patterns.append("Data Emotion_Regulation_Score tidak tersedia.")

    return {
        "lifestyle_profile": {
            "Caffeine_Intake": caffeine,
            "Physical_Activity_Level": activity,
        },
        "psychological_context": {
            "Stress_Level": stress,
            "stress_band": stress_band,
            "Emotion_Regulation_Score": emotion_reg,
        },
        "observed_patterns": patterns,
        "limitations": [
            "Pola gaya hidup dan stres bersifat asosiatif (observasional) dan tidak membuktikan hubungan sebab-akibat terhadap performa kognitif.",
        ],
    }
