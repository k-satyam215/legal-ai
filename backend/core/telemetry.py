"""Process-local telemetry. Only fixed workflow names, decisions and timings."""
import json
import logging
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from uuid import uuid4
from math import ceil
from threading import Lock
from time import perf_counter

logger = logging.getLogger(__name__)
_lock = Lock()
_counts = defaultdict(Counter)
_latencies = defaultdict(lambda: deque(maxlen=256))
_active_trace = ContextVar("legal_ai_trace", default=None)


@contextmanager
def workflow_trace(trace_id: str | None = None):
    trace = {"trace_id": trace_id or uuid4().hex, "spans": []}
    token = _active_trace.set(trace)
    try:
        yield trace
    finally:
        _active_trace.reset(token)

_OPERATIONS = frozenset({"chat", "quick_analysis", "source_review", "notice", "notice_pdf", "checklist",
                         "retrieval", "api_guard", "ui_guard"})
_OUTCOMES = frozenset({"completed", "crosswalk", "sources", "abstained", "blocked", "error",
                       "rate_limited", "cache_hit"})


def record(operation: str, outcome: str, duration_ms: float | None = None) -> None:
    if operation not in _OPERATIONS or outcome not in _OUTCOMES:
        raise ValueError("Unknown telemetry event")
    with _lock:
        _counts[operation][outcome] += 1
        if duration_ms is not None:
            _latencies[operation].append(duration_ms)
    event = {"event": "legal_ai_workflow", "operation": operation,
             "outcome": outcome, "duration_ms": duration_ms}
    trace = _active_trace.get()
    if trace is not None:
        event["trace_id"] = trace["trace_id"]
        if len(trace["spans"]) < 16:
            trace["spans"].append({key: event[key] for key in ("operation", "outcome", "duration_ms")})
    logger.info(json.dumps(event))


def observe(operation: str):
    """Measure shared workflows, whether invoked from Streamlit or FastAPI."""
    def decorate(function):
        @wraps(function)
        def measured(*args, **kwargs):
            started = perf_counter()
            outcome = "error"
            try:
                result = function(*args, **kwargs)
                outcome = "completed"
                if isinstance(result, dict):
                    decision = result.get("_outcome")
                    if decision is not None:
                        result = {key: value for key, value in result.items() if key != "_outcome"}
                        outcome = decision
                    elif result.get("citations"):
                        outcome = "sources"
                    elif "citations" in result:
                        outcome = "abstained"
                return result
            finally:
                record(operation, outcome, round((perf_counter() - started) * 1000, 1))
        return measured
    return decorate


def snapshot() -> dict:
    """Return aggregate counts and nearest-rank p95 over the last 256 timed events."""
    with _lock:
        counts = {operation: dict(outcomes) for operation, outcomes in _counts.items()}
        samples = {operation: sorted(latencies) for operation, latencies in _latencies.items()}
    rows = {}
    for operation, outcomes in sorted(counts.items()):
        durations = samples.get(operation, [])
        rows[operation] = {
            "total": sum(outcomes.values()),
            "outcomes": outcomes,
            "p95_ms": durations[ceil(len(durations) * 0.95) - 1] if durations else None,
            "latency_samples": len(durations),
        }
    return {"scope": "current_process", "latency_window": 256, "workflows": rows}
