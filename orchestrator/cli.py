"""CLI entry point.

Usage:
    py -3 -m orchestrator.cli run              # full daily cycle
    py -3 -m orchestrator.cli ingest           # just Slack -> ClickUp
    py -3 -m orchestrator.cli process-one      # process next pending task
    py -3 -m orchestrator.cli resume <task>    # resume a crashed task
    py -3 -m orchestrator.cli status <task>    # peek at a task's checkpoint
    py -3 -m orchestrator.cli unblock <task>   # clear retry counter + unblock
    py -3 -m orchestrator.cli blocked          # list blocked tasks
"""
from __future__ import annotations

import json
import typer

from . import pipeline as p
from .graph import daily_run, get_task_checkpoint, process_task_graph

app = typer.Typer(add_completion=False, help="Autonomous SDD agent orchestrator.")


@app.command()
def ingest(hours_back: int = 24) -> None:
    """Fetch Slack -> extract -> create ClickUp tickets."""
    print(json.dumps(p.ingest_pipeline(hours_back=hours_back), indent=2))


@app.command()
def process_one() -> None:
    """Pick the oldest pending ClickUp task and run it through the graph."""
    pending = p.get_pending_clickup_tasks()
    if not pending:
        print("No pending tasks.")
        return
    print(json.dumps(process_task_graph(pending[0]), indent=2, default=str))


@app.command()
def resume(task_id: str) -> None:
    """Resume a task from its last checkpoint."""
    pending = {t["id"]: t for t in p.get_pending_clickup_tasks()}
    task = pending.get(task_id, {"id": task_id, "name": "(resumed)"})
    print(json.dumps(process_task_graph(task, resume=True), indent=2, default=str))


@app.command()
def status(task_id: str) -> None:
    """Show the last checkpoint for a task."""
    snap = get_task_checkpoint(task_id)
    if not snap:
        print(f"No checkpoint for task:{task_id}")
        return
    print(json.dumps(snap, indent=2, default=str))


@app.command()
def unblock(task_id: str) -> None:
    """Clear retry counter and remove a task from the blocked list."""
    p.clear_retries(task_id)
    print(f"Unblocked {task_id}")


@app.command()
def blocked() -> None:
    """List currently blocked task IDs and their retry counts."""
    s = p.load_state()
    print(json.dumps({
        "blocked": s.get("blocked_tasks", []),
        "retries": s.get("task_retries", {}),
    }, indent=2))


@app.command()
def run(hours_back: int = 24, max_tasks: int = 5) -> None:
    """Full daily cycle: ingest + process up to N tasks."""
    print(json.dumps(daily_run(hours_back=hours_back, max_tasks=max_tasks),
                     indent=2, default=str))


if __name__ == "__main__":
    app()
