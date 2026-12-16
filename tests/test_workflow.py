"""Integration tests for the compiled SleepMind LangGraph workflow."""

from __future__ import annotations

from src.graph.workflow import get_workflow_mermaid, run_sleepmind_workflow


def test_workflow_mermaid_generated() -> None:
    mermaid = get_workflow_mermaid()
    assert "validate_input" in mermaid
    assert "sleep_agent" in mermaid
    assert "lifestyle_agent" in mermaid
    assert "integration_agent" in mermaid
    assert "recommendation_agent" in mermaid


def test_workflow_end_to_end_with_complete_input() -> None:
    record = {
        "Participant_ID": "P99",
        "Sleep_Hours": 6.2,
        "Sleep_Quality_Score": 9,
        "Daytime_Sleepiness": 11,
        "Caffeine_Intake": 3,
        "Physical_Activity_Level": 5,
        "Stress_Level": 20,
        "Emotion_Regulation_Score": 40,
        "Age": 27,
        "Gender": "Female",
        "BMI": 22.5,
    }
    final_state = run_sleepmind_workflow(record)

    # Participant_ID should be stripped before entering state
    assert "Participant_ID" not in final_state["input_record"]
    assert final_state["data_validation"]["valid"] is True
    assert final_state["sleep_analysis"]
    assert final_state["lifestyle_analysis"]
    assert final_state["attention_analysis"]
    assert final_state["memory_analysis"]
    assert final_state["cognitive_integration"]
    assert final_state["recommendation"]["recommendations"]

    executed_nodes = {entry["node"] for entry in final_state["agent_trace"]}
    assert {
        "validate_input",
        "sleep_agent",
        "lifestyle_agent",
        "cognitive_dispatch",
        "attention_agent",
        "memory_agent",
        "integration_agent",
        "recommendation_agent",
    }.issubset(executed_nodes)


def test_workflow_handles_empty_input_gracefully() -> None:
    final_state = run_sleepmind_workflow({})
    assert final_state["data_validation"]["valid"] is False
    assert final_state["routing_decision"] == "insufficient_data_to_recommendation"
    assert final_state["recommendation"]["recommendations"]
