"""Shared state schema for the SleepMind LangGraph workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class SleepMindState(TypedDict):
    """Shared state passed across all LangGraph nodes."""

    input_record: dict[str, Any]
    data_validation: dict[str, Any]
    sleep_analysis: dict[str, Any]
    lifestyle_analysis: dict[str, Any]
    attention_analysis: dict[str, Any]
    memory_analysis: dict[str, Any]
    cognitive_integration: dict[str, Any]
    recommendation: dict[str, Any]
    routing_decision: str
    retry_count: int
    max_retries: int
    agent_trace: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]
