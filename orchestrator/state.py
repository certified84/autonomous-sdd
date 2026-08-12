"""Typed state passed between LangGraph nodes."""
from __future__ import annotations
from typing import Optional, TypedDict
from pathlib import Path


class AgentState(TypedDict, total=False):
    # Task under work
    task: dict                      # ClickUp task payload
    repo_name: str
    repo_path: Path
    branch: str
    base_branch: str

    # Coding / review
    coded: bool
    review_verdict: dict            # {verdict, reason, issues}
    review_retries: int

    # Output
    pr_url: Optional[str]
    result_status: str              # done | skipped | failed | error
    reason: Optional[str]

    # Bookkeeping
    error: Optional[str]
