"""Compiled LangGraph workflow for SleepMind."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from config.settings import get_settings
from src.graph.nodes import (
    attention_agent_node,
    cognitive_dispatch_node,
    increment_retry_node,
    integration_agent_node,
    lifestyle_agent_node,
    memory_agent_node,
    recommendation_agent_node,
    sleep_agent_node,
    validate_input_node,
)
from src.graph.routing import route_after_integration, route_after_validation
from src.graph.state import SleepMindState


@lru_cache(maxsize=1)
def build_workflow() -> Any:
    """Build and compile the SleepMind multi-agent LangGraph StateGraph."""
    graph = StateGraph(SleepMindState)

    graph.add_node("validate_input", validate_input_node)
    graph.add_node("sleep_agent", sleep_agent_node)
    graph.add_node("lifestyle_agent", lifestyle_agent_node)
    graph.add_node("cognitive_dispatch", cognitive_dispatch_node)
    graph.add_node("attention_agent", attention_agent_node)
    graph.add_node("memory_agent", memory_agent_node)
    graph.add_node("integration_agent", integration_agent_node)
    graph.add_node("feedback_loop", increment_retry_node)
    graph.add_node("recommendation_agent", recommendation_agent_node)

    graph.add_edge(START, "validate_input")

    graph.add_conditional_edges(
        "validate_input",
        route_after_validation,
        ["sleep_agent", "lifestyle_agent", "recommendation_agent"],
    )

    graph.add_edge("sleep_agent", "cognitive_dispatch")
    graph.add_edge("lifestyle_agent", "cognitive_dispatch")

    graph.add_edge("cognitive_dispatch", "attention_agent")
    graph.add_edge("cognitive_dispatch", "memory_agent")

    graph.add_edge("attention_agent", "integration_agent")
    graph.add_edge("memory_agent", "integration_agent")

    graph.add_conditional_edges(
        "integration_agent",
        route_after_integration,
        {
            "feedback_loop": "feedback_loop",
            "recommendation_agent": "recommendation_agent",
        },
    )

    graph.add_edge("feedback_loop", "sleep_agent")
    graph.add_edge("feedback_loop", "lifestyle_agent")

    graph.add_edge("recommendation_agent", END)

    return graph.compile()


def get_workflow_mermaid() -> str:
    """Return Mermaid diagram string directly from the compiled LangGraph."""
    app = build_workflow()
    return app.get_graph().draw_mermaid()


def run_sleepmind_workflow(input_record: dict[str, Any]) -> dict[str, Any]:
    """Execute the full SleepMind LangGraph workflow for a single input record."""
    settings = get_settings()
    app = build_workflow()

    # Strip Participant_ID from state sent to agents/LLM if not needed
    sanitized_record = {k: v for k, v in input_record.items() if k != "Participant_ID"}

    initial_state: SleepMindState = {
        "input_record": sanitized_record,
        "data_validation": {},
        "sleep_analysis": {},
        "lifestyle_analysis": {},
        "attention_analysis": {},
        "memory_analysis": {},
        "cognitive_integration": {},
        "recommendation": {},
        "routing_decision": "",
        "retry_count": 0,
        "max_retries": settings.max_feedback_retries,
        "agent_trace": [],
        "errors": [],
    }
    return app.invoke(initial_state)
