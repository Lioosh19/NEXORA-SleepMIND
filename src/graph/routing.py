"""Conditional routing functions for the SleepMind LangGraph workflow."""

from __future__ import annotations

from src.graph.state import SleepMindState


def route_after_validation(state: SleepMindState) -> list[str] | str:
    """Fan out to parallel sleep & lifestyle agents if valid, else skip to recommendation."""
    validation = state.get("data_validation", {})
    if not validation.get("valid", False):
        return "recommendation_agent"
    return ["sleep_agent", "lifestyle_agent"]


def route_after_integration(state: SleepMindState) -> str:
    """Route to feedback loop if re-analysis is requested and within retry limit."""
    decision = state.get("routing_decision", "proceed_to_recommendation")
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    if decision == "reanalyze" and retry_count < max_retries:
        return "feedback_loop"
    return "recommendation_agent"
