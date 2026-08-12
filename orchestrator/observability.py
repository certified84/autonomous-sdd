"""Structured logging + LLM usage/cost tracking.

Two JSONL sinks next to the notebook:
- `logs/agent.jsonl`   → one line per event (node start/end, error, PR, notify)
- `logs/usage.jsonl`   → one line per LLM call (model, tokens, latency)

Also configures LangSmith tracing if `LANGCHAIN_API_KEY` is set (no-op otherwise).
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)
AGENT_LOG = LOGS_DIR / "agent.jsonl"
USAGE_LOG = LOGS_DIR / "usage.jsonl"


# ─── Structured event log ────────────────────────────────────────
class JsonlHandler(logging.Handler):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def emit(self, record: logging.LogRecord) -> None:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "msg": record.getMessage(),
        }
        for k, v in record.__dict__.get("extra_fields", {}).items():
            payload[k] = v
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")


def _configure() -> logging.Logger:
    log = logging.getLogger("programbot")
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    log.addHandler(JsonlHandler(AGENT_LOG))
    stream = logging.StreamHandler()
    stream.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(stream)
    log.propagate = False

    # LangSmith is opt-in via env var. If set, LangGraph auto-emits traces.
    if os.getenv("LANGCHAIN_API_KEY"):
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_PROJECT", "programbot")
    return log


log = _configure()


def event(msg: str, **fields: Any) -> None:
    """Emit a structured event. Fields land in the JSONL as top-level keys."""
    log.info(msg, extra={"extra_fields": fields})


def error(msg: str, **fields: Any) -> None:
    log.error(msg, extra={"extra_fields": fields})


@contextmanager
def timed(node: str, task_id: Optional[str] = None):
    """Log start/end of a graph node with duration."""
    t0 = time.perf_counter()
    event(f"{node}.start", node=node, task_id=task_id)
    try:
        yield
        event(f"{node}.end", node=node, task_id=task_id,
              duration_ms=int((time.perf_counter() - t0) * 1000))
    except Exception as e:
        error(f"{node}.error", node=node, task_id=task_id,
              duration_ms=int((time.perf_counter() - t0) * 1000),
              error=repr(e))
        raise


# ─── LLM usage tracking ──────────────────────────────────────────
def record_usage(model: str, purpose: str, resp: Any,
                 latency_ms: int, task_id: Optional[str] = None) -> None:
    """Extract token counts from a LiteLLM response and log them."""
    usage = getattr(resp, "usage", None) or (
        resp.get("usage", {}) if isinstance(resp, dict) else {}
    )
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id,
        "model": model,
        "purpose": purpose,           # "extract" | "review" | "coder"
        "latency_ms": latency_ms,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "total_tokens": (usage or {}).get("total_tokens"),
    }
    with USAGE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def tracked_completion(model: str, purpose: str, task_id: Optional[str] = None, **kwargs):
    """Wrapper around litellm.completion that logs latency + tokens."""
    from litellm import completion  # local import so this file has no hard dep on litellm at import time
    t0 = time.perf_counter()
    resp = completion(model=model, **kwargs)
    latency = int((time.perf_counter() - t0) * 1000)
    try:
        record_usage(model, purpose, resp, latency, task_id)
    except Exception as e:
        error("usage.log_failed", error=repr(e))
    return resp
