"""Unit tests for all 6 SleepMind agents."""

from __future__ import annotations

from src.agents.attention_agent import run_attention_agent
from src.agents.integration_agent import run_integration_agent
from src.agents.lifestyle_agent import run_lifestyle_agent
from src.agents.memory_agent import run_memory_agent
from src.agents.recommendation_agent import run_recommendation_agent
from src.agents.sleep_agent import run_sleep_agent

SAMPLE_RECORD = {
    "Sleep_Hours": 5.5,
    "Sleep_Quality_Score": 12,
    "Daytime_Sleepiness": 14,
    "Caffeine_Intake": 4,
    "Physical_Activity_Level": 2,
    "Stress_Level": 28,
    "Emotion_Regulation_Score": 35,
    "Age": 24,
    "Gender": "Male",
    "BMI": 24.5,
    "Stroop_Task_Reaction_Time": 3.4,
    "PVT_Reaction_Time": 350.0,
    "N_Back_Accuracy": 72.0,
}


def test_sleep_agent_output_structure() -> None:
    res = run_sleep_agent(SAMPLE_RECORD)
    assert "sleep_profile" in res
    assert "sleep_observations" in res
    assert "data_quality_flags" in res
    assert "limitations" in res
    assert res["sleep_profile"]["duration_band"] == "durasi_pendek (<6 jam)"


def test_lifestyle_agent_output_structure() -> None:
    res = run_lifestyle_agent(SAMPLE_RECORD)
    assert "lifestyle_profile" in res
    assert "psychological_context" in res
    assert "observed_patterns" in res
    assert "stres_tinggi" in res["psychological_context"]["stress_band"]


def test_attention_and_memory_agents_distinguish_actual_and_prediction() -> None:
    att = run_attention_agent(SAMPLE_RECORD)
    mem = run_memory_agent(SAMPLE_RECORD)
    assert att["attention_assessment"]["actual_measurement"] == 3.4
    assert "Stroop_Task_Reaction_Time" in att["model_prediction"]
    assert mem["working_memory_assessment"]["actual_measurement"] == 72.0
    assert "N_Back_Accuracy" in mem["model_prediction"]


def test_integration_and_recommendation_agents() -> None:
    s = run_sleep_agent(SAMPLE_RECORD)
    l = run_lifestyle_agent(SAMPLE_RECORD)
    a = run_attention_agent(SAMPLE_RECORD)
    m = run_memory_agent(SAMPLE_RECORD)
    integ = run_integration_agent(SAMPLE_RECORD, s, l, a, m)
    rec = run_recommendation_agent(SAMPLE_RECORD, s, l, integ)

    assert integ["follow_up_requests"] == []
    assert len(rec["recommendations"]) >= 1
    assert "bukan merupakan diagnosis medis" in rec["safety_note"].lower()
