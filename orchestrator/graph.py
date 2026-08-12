"""LangGraph pipeline for one ClickUp task -> PR.

Nodes:
  gate -> prepare_repo -> code -> review -> (maybe retry) -> open_pr -> notify

Conditional edges:
  gate    : allowed? -> prepare_repo | notify (skip / blocked / invalid)
  code    : coded? -> review | no_changes
  review  : approve -> open_pr
            request_changes -> apply_feedback (once) | give_up
            reject -> rejected
"""
from __future__ import annotations

import os
import sqlite3
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from . import pipeline as p
from .observability import error, event
from .state import AgentState

MAX_REVIEW_RETRIES = 1
CHECKPOINT_DB = Path("agent-checkpoints.sqlite")
RUN_LOCK = Path("agent-run.lock")


# ─── Concurrency lock ─────────────────────────────────────────────
@contextmanager
def daily_run_lock():
    """Prevent two daily_runs from stomping on each other. Best-effort file lock."""
    if RUN_LOCK.exists():
        try:
            pid = int(RUN_LOCK.read_text().strip())
        except ValueError:
            pid = -1
        # If the pid is us or a still-alive process on this host, refuse.
        if pid == os.getpid():
            pass  # re-entrant, fine
        else:
            raise RuntimeError(
                f"Another agent run is holding {RUN_LOCK} (pid={pid}). "
                "Delete the file if you're sure it's stale."
            )
    RUN_LOCK.write_text(str(os.getpid()))
    try:
        yield
    finally:
        try:
            RUN_LOCK.unlink()
        except FileNotFoundError:
            pass


# ─── Nodes ────────────────────────────────────────────────────────
def node_gate(state: AgentState) -> AgentState:
    task = state["task"]
    task_id = task["id"]

    # Blocked (exceeded retries) → skip
    if p.is_blocked(task_id):
        return {**state, "result_status": "skipped",
                "reason": f"task blocked after {p.MAX_TASK_RETRIES} failed attempts"}

    # Task quality gate
    ok, reason = p.validate_task(task)
    if not ok:
        return {**state, "result_status": "skipped", "reason": f"invalid task: {reason}"}

    repo_name = p.extract_repo_from_task(task)
    if not repo_name:
        return {**state, "result_status": "skipped", "reason": "no_repo"}
    if p.ALLOWED_REPOS and repo_name not in p.ALLOWED_REPOS:
        return {**state, "result_status": "skipped", "reason": "repo_not_allowed",
                "repo_name": repo_name}

    p.update_clickup_status(task_id, p.STATUS_PICKED_UP)
    event("gate.picked_up", task_id=task_id, repo=repo_name)
    return {**state, "repo_name": repo_name, "review_retries": 0}


def node_prepare_repo(state: AgentState) -> AgentState:
    task = state["task"]
    repo_path, branch, base = p.prepare_repo(
        state["repo_name"], task["id"], task["name"])
    return {**state, "repo_path": repo_path, "branch": branch, "base_branch": base}


def node_code(state: AgentState) -> AgentState:
    coded = p.run_coding_agent(state["repo_path"], state["task"])
    return {**state, "coded": coded}


def node_review(state: AgentState) -> AgentState:
    verdict = p.review_changes(state["repo_path"], state["task"], state["base_branch"])
    return {**state, "review_verdict": verdict}


def node_apply_feedback(state: AgentState) -> AgentState:
    p.apply_reviewer_feedback(state["repo_path"], state["task"], state["review_verdict"])
    return {**state, "review_retries": state.get("review_retries", 0) + 1}


def node_open_pr(state: AgentState) -> AgentState:
    pr = p.open_pr(state["repo_path"], state["branch"],
                   state["base_branch"], state["task"])
    if not pr:
        return {**state, "result_status": "failed", "reason": "pr_failed", "pr_url": None}
    p.update_clickup_status(state["task"]["id"], p.STATUS_DONE)
    p.clear_retries(state["task"]["id"])
    return {**state, "pr_url": pr, "result_status": "done"}


def node_notify(state: AgentState) -> AgentState:
    task = state["task"]
    status = state.get("result_status", "unknown")
    task_id = task["id"]

    if status == "done":
        note = (state.get("review_verdict") or {}).get("reason") or ""
    else:
        # Only bump retry counter for real failures (not skips like invalid/blocked)
        if state.get("repo_name") and status in ("failed", "error"):
            count = p.increment_retry(task_id)
            if p.is_blocked(task_id):
                event("task.blocked", task_id=task_id, retries=count)
        # Reset ClickUp only if we picked it up
        if state.get("repo_name"):
            p.update_clickup_status(task_id, p.STATUS_RESET)
        note = state.get("reason") or (state.get("review_verdict") or {}).get("reason") or ""

    p.notify_owner(task, state.get("pr_url"), success=(status == "done"), note=note)
    return state


# ─── Edge routing ─────────────────────────────────────────────────
def route_after_gate(state: AgentState) -> str:
    return "notify" if state.get("result_status") == "skipped" else "prepare_repo"


def route_after_code(state: AgentState) -> str:
    return "review" if state.get("coded") else "no_changes"


def node_mark_no_changes(state: AgentState) -> AgentState:
    return {**state, "result_status": "failed", "reason": "no_changes"}


def route_after_review(state: AgentState) -> str:
    v = state.get("review_verdict", {}).get("verdict")
    if v == "approve":
        return "open_pr"
    if v == "reject":
        return "reject"
    if state.get("review_retries", 0) < MAX_REVIEW_RETRIES:
        return "retry"
    return "give_up"


def node_mark_rejected(state: AgentState) -> AgentState:
    v = state.get("review_verdict", {})
    return {**state, "result_status": "failed",
            "reason": f"reviewer rejected: {v.get('reason','')}"}


def node_mark_give_up(state: AgentState) -> AgentState:
    v = state.get("review_verdict", {})
    return {**state, "result_status": "failed",
            "reason": f"unresolved after retry: {v.get('reason','')}"}


# ─── Build the graph ──────────────────────────────────────────────
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("gate", node_gate)
    g.add_node("prepare_repo", node_prepare_repo)
    g.add_node("code", node_code)
    g.add_node("no_changes", node_mark_no_changes)
    g.add_node("review", node_review)
    g.add_node("apply_feedback", node_apply_feedback)
    g.add_node("rejected", node_mark_rejected)
    g.add_node("give_up", node_mark_give_up)
    g.add_node("open_pr", node_open_pr)
    g.add_node("notify", node_notify)

    g.set_entry_point("gate")
    g.add_conditional_edges("gate", route_after_gate,
                            {"notify": "notify", "prepare_repo": "prepare_repo"})
    g.add_edge("prepare_repo", "code")
    g.add_conditional_edges("code", route_after_code,
                            {"no_changes": "no_changes", "review": "review"})
    g.add_edge("no_changes", "notify")
    g.add_conditional_edges("review", route_after_review, {
        "open_pr": "open_pr",
        "retry": "apply_feedback",
        "reject": "rejected",
        "give_up": "give_up",
    })
    g.add_edge("apply_feedback", "review")
    g.add_edge("rejected", "notify")
    g.add_edge("give_up", "notify")
    g.add_edge("open_pr", "notify")
    g.add_edge("notify", END)

    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return g.compile(checkpointer=checkpointer)


GRAPH = build_graph()


def _thread_config(task_id: str) -> dict:
    return {"configurable": {"thread_id": f"task:{task_id}"}}


def process_task_graph(task: dict, resume: bool = False) -> dict:
    config = _thread_config(task["id"])
    try:
        if resume:
            result = GRAPH.invoke(None, config=config)
        else:
            result = GRAPH.invoke({"task": task}, config=config)
    except Exception as e:
        error("graph.exception", task_id=task["id"], error=repr(e))
        p.increment_retry(task["id"])
        p.notify_owner(task, None, success=False, note=f"Uncaught error: {e}")
        return {"task_id": task["id"], "status": "error", "reason": str(e)}
    return {
        "task_id": task["id"],
        "status": result.get("result_status"),
        "reason": result.get("reason"),
        "pr": result.get("pr_url"),
        "review": result.get("review_verdict"),
    }


def get_task_checkpoint(task_id: str) -> dict | None:
    snapshot = GRAPH.get_state(_thread_config(task_id))
    if not snapshot or not snapshot.values:
        return None
    return {"next_nodes": list(snapshot.next), "state": snapshot.values}


def daily_run(hours_back: int = 24, max_tasks: int = 5) -> dict:
    with daily_run_lock():
        event("daily_run.start", hours_back=hours_back, max_tasks=max_tasks)
        ingest = p.ingest_pipeline(hours_back=hours_back)
        pending = p.get_pending_clickup_tasks()
        results = [process_task_graph(t) for t in pending[:max_tasks]]
        event("daily_run.end", processed=len(results))
        return {"ingest": ingest, "processed": results}
