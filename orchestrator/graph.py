"""LangGraph pipeline for one ClickUp task → PR.

Nodes:
  gate → prepare_repo → code → review → (maybe retry) → open_pr → notify

Conditional edges:
  gate            : allowed? -> prepare_repo | notify (skip)
  review          : approve  -> open_pr
                    request  -> apply_feedback (if retries left) | notify (fail)
                    reject   -> notify (fail)
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from . import pipeline as p
from .state import AgentState

MAX_REVIEW_RETRIES = 1
CHECKPOINT_DB = Path("agent-checkpoints.sqlite")


# ─── Nodes ────────────────────────────────────────────────────────
def node_gate(state: AgentState) -> AgentState:
    task = state["task"]
    repo_name = p.extract_repo_from_task(task)
    if not repo_name:
        return {**state, "result_status": "skipped", "reason": "no_repo"}
    if p.ALLOWED_REPOS and repo_name not in p.ALLOWED_REPOS:
        return {**state, "result_status": "skipped", "reason": "repo_not_allowed",
                "repo_name": repo_name}
    p.update_clickup_status(task["id"], p.STATUS_PICKED_UP)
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
    return {**state, "pr_url": pr, "result_status": "done"}


def node_notify(state: AgentState) -> AgentState:
    task = state["task"]
    status = state.get("result_status", "unknown")
    if status not in ("done",):
        # Only reset ClickUp status if we actually picked it up
        if state.get("repo_name"):
            p.update_clickup_status(task["id"], p.STATUS_RESET)
    note = state.get("reason") or (state.get("review_verdict") or {}).get("reason") or ""
    p.notify_owner(task, state.get("pr_url"), success=(status == "done"), note=note)
    return state


# ─── Edge routing ─────────────────────────────────────────────────
def route_after_gate(state: AgentState) -> str:
    return "notify" if state.get("result_status") == "skipped" else "prepare_repo"


def route_after_code(state: AgentState) -> str:
    if not state.get("coded"):
        return "no_changes"
    return "review"


def node_mark_no_changes(state: AgentState) -> AgentState:
    return {**state, "result_status": "failed", "reason": "no_changes"}


def route_after_review(state: AgentState) -> str:
    v = state.get("review_verdict", {}).get("verdict")
    if v == "approve":
        return "open_pr"
    if v == "reject":
        return "reject"
    # request_changes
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

    # Persist state after every node so a crashed run resumes from the last completed step.
    # Each ClickUp task_id becomes a thread_id — resuming with the same id continues that run.
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return g.compile(checkpointer=checkpointer)


GRAPH = build_graph()


def _thread_config(task_id: str) -> dict:
    return {"configurable": {"thread_id": f"task:{task_id}"}}


def process_task_graph(task: dict, resume: bool = False) -> dict:
    """Run one task through the graph.

    If `resume=True` and there's a checkpoint for this task_id, LangGraph picks
    up from the last completed node instead of restarting from `gate`.
    """
    config = _thread_config(task["id"])
    if resume:
        # `None` as input tells LangGraph to continue from checkpoint state
        result = GRAPH.invoke(None, config=config)
    else:
        result = GRAPH.invoke({"task": task}, config=config)
    return {
        "task_id": task["id"],
        "status": result.get("result_status"),
        "reason": result.get("reason"),
        "pr": result.get("pr_url"),
        "review": result.get("review_verdict"),
    }


def get_task_checkpoint(task_id: str) -> dict | None:
    """Peek at where a task is in the graph. Returns {node, state} or None."""
    snapshot = GRAPH.get_state(_thread_config(task_id))
    if not snapshot or not snapshot.values:
        return None
    return {
        "next_nodes": list(snapshot.next),
        "state": snapshot.values,
    }


def daily_run(hours_back: int = 24, max_tasks: int = 5) -> dict:
    ingest = p.ingest_pipeline(hours_back=hours_back)
    pending = p.get_pending_clickup_tasks()
    results = [process_task_graph(t) for t in pending[:max_tasks]]
    return {"ingest": ingest, "processed": results}
