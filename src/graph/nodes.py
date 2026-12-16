"""LangGraph node functions wrapping each SleepMind agent with tracing and error handling."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from src.agents.attention_agent import run_attention_agent
from src.agents.integration_agent import run_integration_agent
from src.agents.lifestyle_agent import run_lifestyle_agent
from src.agents.memory_agent import run_memory_agent
from src.agents.recommendation_agent import run_recommendation_agent
from src.agents.sleep_agent import run_sleep_agent
from src.graph.state import SleepMindState

REQUIRED_CORE_KEYS = ("Sleep_Hours", "Sleep_Quality_Score", "Daytime_Sleepiness")


def _trace_entry(
    node_name: str,
    status: str,
    duration_ms: float,
    summary: str,
) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "node": node_name,
        "status": status,
        "duration_ms": round(duration_ms, 2),
        "summary": summary,
    }


def validate_input_node(state: SleepMindState) -> dict[str, Any]:
    """Validate input record before dispatching parallel analysis agents."""
    t0 = time.perf_counter()
    record = state.get("input_record") or {}

    if not isinstance(record, dict) or not record:
        msg = "input_record kosong atau bukan dictionary."
        return {
            "data_validation": {"valid": False, "missing_core": list(REQUIRED_CORE_KEYS), "reason": msg},
            "routing_decision": "insufficient_data_to_recommendation",
            "errors": [msg],
            "agent_trace": [
                _trace_entry("validate_input", "failed", (time.perf_counter() - t0) * 1000, msg)
            ],
        }

    missing_core = [k for k in REQUIRED_CORE_KEYS if record.get(k) is None]
    # Remove Participant_ID before any downstream LLM/agent usage if present
    has_any_signal = any(v is not None for k, v in record.items() if k != "Participant_ID")

    valid = bool(has_any_signal)
    status = "success" if valid else "failed"
    summary = (
        f"Input valid ({len(record)} field, missing_core={missing_core})."
        if valid
        else "Tidak ada field fitur yang terisi."
    )
    return {
        "data_validation": {
            "valid": valid,
            "missing_core": missing_core,
            "n_fields": len(record),
        },
        "agent_trace": [
            _trace_entry("validate_input", status, (time.perf_counter() - t0) * 1000, summary)
        ],
    }


def sleep_agent_node(state: SleepMindState) -> dict[str, Any]:
    """Run Agent 1 (Sleep Pattern Analyst)."""
    t0 = time.perf_counter()
    try:
        res = run_sleep_agent(state["input_record"])
        return {
            "sleep_analysis": res,
            "agent_trace": [
                _trace_entry(
                    "sleep_agent",
                    "success",
                    (time.perf_counter() - t0) * 1000,
                    f"Profil tidur: {res['sleep_profile'].get('duration_band')}",
                )
            ],
        }
    except Exception as exc:
        err = f"sleep_agent error: {exc}"
        return {
            "sleep_analysis": {},
            "errors": [err],
            "agent_trace": [
                _trace_entry("sleep_agent", "error", (time.perf_counter() - t0) * 1000, err)
            ],
        }


def lifestyle_agent_node(state: SleepMindState) -> dict[str, Any]:
    """Run Agent 2 (Lifestyle & Psychological Analyst)."""
    t0 = time.perf_counter()
    try:
        res = run_lifestyle_agent(state["input_record"])
        return {
            "lifestyle_analysis": res,
            "agent_trace": [
                _trace_entry(
                    "lifestyle_agent",
                    "success",
                    (time.perf_counter() - t0) * 1000,
                    f"Konteks stres: {res['psychological_context'].get('stress_band')}",
                )
            ],
        }
    except Exception as exc:
        err = f"lifestyle_agent error: {exc}"
        return {
            "lifestyle_analysis": {},
            "errors": [err],
            "agent_trace": [
                _trace_entry("lifestyle_agent", "error", (time.perf_counter() - t0) * 1000, err)
            ],
        }


def cognitive_dispatch_node(state: SleepMindState) -> dict[str, Any]:
    """Synchronization barrier after sleep & lifestyle parallel branches."""
    t0 = time.perf_counter()
    return {
        "agent_trace": [
            _trace_entry(
                "cognitive_dispatch",
                "success",
                (time.perf_counter() - t0) * 1000,
                "Sinkronisasi Agent 1 & 2 selesai; memulai Agent 3 & 4 secara paralel.",
            )
        ]
    }


def attention_agent_node(state: SleepMindState) -> dict[str, Any]:
    """Run Agent 3 (Attention & Alertness Analyst)."""
    t0 = time.perf_counter()
    try:
        res = run_attention_agent(state["input_record"])
        return {
            "attention_analysis": res,
            "agent_trace": [
                _trace_entry(
                    "attention_agent",
                    "success",
                    (time.perf_counter() - t0) * 1000,
                    "Penilaian Stroop & PVT selesai.",
                )
            ],
        }
    except Exception as exc:
        err = f"attention_agent error: {exc}"
        return {
            "attention_analysis": {},
            "errors": [err],
            "agent_trace": [
                _trace_entry("attention_agent", "error", (time.perf_counter() - t0) * 1000, err)
            ],
        }


def memory_agent_node(state: SleepMindState) -> dict[str, Any]:
    """Run Agent 4 (Working Memory Analyst)."""
    t0 = time.perf_counter()
    try:
        res = run_memory_agent(state["input_record"])
        return {
            "memory_analysis": res,
            "agent_trace": [
                _trace_entry(
                    "memory_agent",
                    "success",
                    (time.perf_counter() - t0) * 1000,
                    "Penilaian N-Back selesai.",
                )
            ],
        }
    except Exception as exc:
        err = f"memory_agent error: {exc}"
        return {
            "memory_analysis": {},
            "errors": [err],
            "agent_trace": [
                _trace_entry("memory_agent", "error", (time.perf_counter() - t0) * 1000, err)
            ],
        }


def integration_agent_node(state: SleepMindState) -> dict[str, Any]:
    """Run Agent 5 (Cognitive Integration Analyst) and determine routing."""
    t0 = time.perf_counter()
    try:
        res = run_integration_agent(
            input_record=state["input_record"],
            sleep_analysis=state.get("sleep_analysis", {}),
            lifestyle_analysis=state.get("lifestyle_analysis", {}),
            attention_analysis=state.get("attention_analysis", {}),
            memory_analysis=state.get("memory_analysis", {}),
            retry_count=state.get("retry_count", 0),
        )
        follow_ups = res.get("follow_up_requests", [])
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)

        if follow_ups and retry_count < max_retries:
            routing = "reanalyze"
        else:
            routing = "proceed_to_recommendation"

        return {
            "cognitive_integration": res,
            "routing_decision": routing,
            "agent_trace": [
                _trace_entry(
                    "integration_agent",
                    "success",
                    (time.perf_counter() - t0) * 1000,
                    f"Evidence={res.get('evidence_strength')}, routing={routing}, follow_ups={follow_ups}",
                )
            ],
        }
    except Exception as exc:
        err = f"integration_agent error: {exc}"
        return {
            "cognitive_integration": {},
            "routing_decision": "proceed_to_recommendation",
            "errors": [err],
            "agent_trace": [
                _trace_entry("integration_agent", "error", (time.perf_counter() - t0) * 1000, err)
            ],
        }


def increment_retry_node(state: SleepMindState) -> dict[str, Any]:
    """Increment retry_count before looping back for controlled re-analysis."""
    t0 = time.perf_counter()
    new_count = state.get("retry_count", 0) + 1
    return {
        "retry_count": new_count,
        "agent_trace": [
            _trace_entry(
                "feedback_loop",
                "retrying",
                (time.perf_counter() - t0) * 1000,
                f"Memicu analisis ulang terkontrol (retry_count={new_count}).",
            )
        ],
    }


def recommendation_agent_node(state: SleepMindState) -> dict[str, Any]:
    """Run Agent 6 (Recommendation Agent)."""
    t0 = time.perf_counter()
    try:
        res = run_recommendation_agent(
            input_record=state.get("input_record", {}),
            sleep_analysis=state.get("sleep_analysis", {}),
            lifestyle_analysis=state.get("lifestyle_analysis", {}),
            cognitive_integration=state.get("cognitive_integration", {}),
        )
        return {
            "recommendation": res,
            "agent_trace": [
                _trace_entry(
                    "recommendation_agent",
                    "success",
                    (time.perf_counter() - t0) * 1000,
                    f"Rekomendasi disusun ({res.get('generation_mode')}).",
                )
            ],
        }
    except Exception as exc:
        err = f"recommendation_agent error: {exc}"
        return {
            "recommendation": {
                "summary": "Rekomendasi umum karena terjadi kendala saat menyusun ringkasan.",
                "recommendations": [
                    "Jaga durasi dan konsistensi jadwal tidur harian."
                ],
                "supporting_observations": [],
                "safety_note": "Bukan diagnosis medis.",
                "generation_mode": "error_fallback",
            },
            "errors": [err],
            "agent_trace": [
                _trace_entry("recommendation_agent", "error", (time.perf_counter() - t0) * 1000, err)
            ],
        }
