"""Slack → tasks → ClickUp ingestion + code/review/PR execution.

Single source of truth for both the notebook and the LangGraph orchestrator.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from git import GitCommandError, Repo
from pydantic import BaseModel, Field
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from slack_sdk.http_retry.builtin_handlers import RateLimitErrorRetryHandler

from .observability import event, error, tracked_completion

load_dotenv()

# ─── Config ────────────────────────────────────────────────────────
SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN")
SLACK_CHANNEL_ID = os.getenv("SLACK_CHANNEL_ID")
SLACK_OWNER_USER_ID = os.getenv("SLACK_OWNER_USER_ID")
CLICKUP_TOKEN = os.getenv("CLICKUP_TOKEN")
CLICKUP_LIST_ID = os.getenv("CLICKUP_LIST_ID")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_OWNER = os.getenv("GITHUB_OWNER")
DEFAULT_REPO = os.getenv("DEFAULT_REPO")
ALLOWED_REPOS = {r.strip() for r in (os.getenv("ALLOWED_REPOS") or "").split(",") if r.strip()}
REPO_BASE_DIR = Path(os.getenv("REPO_BASE_DIR", "./agent-workspace"))
LLM_MODEL = os.getenv("GEMINI_MODEL") or os.getenv("OLLAMA_MODEL") or "ollama/qwen2.5:7b"
CODER_MODEL = os.getenv("CODER_MODEL") or LLM_MODEL
REVIEWER_MODEL = os.getenv("REVIEWER_MODEL") or CODER_MODEL

MAX_TASK_RETRIES = int(os.getenv("MAX_TASK_RETRIES", "2"))
MIN_TASK_DESC_CHARS = 20
AIDER_MAP_TOKENS = int(os.getenv("AIDER_MAP_TOKENS", "2048"))

REPO_BASE_DIR.mkdir(parents=True, exist_ok=True)
STATE_PATH = Path("state.json")

CLICKUP_PRIORITY = {"urgent": 1, "high": 2, "normal": 3, "low": 4}
OPEN_STATUSES = {"to do", "open", "in progress"}
STATUS_PICKED_UP = "in progress"
STATUS_DONE = "complete"
STATUS_RESET = "to do"

TEST_CMDS = {
    "vitest": "npx vitest run",
    "jest": "npx jest --passWithNoTests",
    "npm": "npm test --silent",
    "pytest": "pytest -q",
    "gotest": "go test ./...",
    "cargotest": "cargo test",
}


# ─── State persistence ─────────────────────────────────────────────
def load_state() -> dict:
    if STATE_PATH.exists():
        s = json.loads(STATE_PATH.read_text())
    else:
        s = {}
    s.setdefault("last_slack_ts", None)
    s.setdefault("seen_slack_ts", [])
    s.setdefault("task_retries", {})   # {task_id: count}
    s.setdefault("blocked_tasks", [])  # tasks that hit MAX_TASK_RETRIES
    return s


def save_state(state: dict) -> None:
    state["seen_slack_ts"] = list(dict.fromkeys(state.get("seen_slack_ts", [])))[-500:]
    STATE_PATH.write_text(json.dumps(state, indent=2))


def get_retry_count(task_id: str) -> int:
    return int(load_state().get("task_retries", {}).get(task_id, 0))


def increment_retry(task_id: str) -> int:
    s = load_state()
    s["task_retries"][task_id] = int(s["task_retries"].get(task_id, 0)) + 1
    if s["task_retries"][task_id] >= MAX_TASK_RETRIES and task_id not in s["blocked_tasks"]:
        s["blocked_tasks"].append(task_id)
    save_state(s)
    return s["task_retries"][task_id]


def is_blocked(task_id: str) -> bool:
    return task_id in load_state().get("blocked_tasks", [])


def clear_retries(task_id: str) -> None:
    s = load_state()
    s["task_retries"].pop(task_id, None)
    if task_id in s["blocked_tasks"]:
        s["blocked_tasks"].remove(task_id)
    save_state(s)


# ─── Task model ────────────────────────────────────────────────────
class Task(BaseModel):
    title: str = Field(description="Short imperative title, <80 chars")
    description: str = Field(description="1-3 sentences of context")
    repo: Optional[str] = None
    priority: str = "normal"
    acceptance_criteria: list[str] = Field(default_factory=list)
    source_user: Optional[str] = None
    source_ts: Optional[str] = None


# ─── Slack ─────────────────────────────────────────────────────────
def _slack_client() -> WebClient:
    """WebClient with automatic retry on 429s."""
    return WebClient(
        token=SLACK_BOT_TOKEN,
        retry_handlers=[RateLimitErrorRetryHandler(max_retry_count=3)],
    )


def fetch_slack_messages(hours_back: int = 24, limit: int = 200,
                         oldest_ts: Optional[str] = None,
                         skip_ts: Optional[set[str]] = None) -> list[dict]:
    client = _slack_client()
    oldest = oldest_ts or str(
        (datetime.now(timezone.utc) - timedelta(hours=hours_back)).timestamp()
    )
    skip_ts = skip_ts or set()
    resp = client.conversations_history(channel=SLACK_CHANNEL_ID, oldest=oldest, limit=limit)
    raw = resp.get("messages", [])

    user_cache: dict[str, str] = {}

    def username(uid: Optional[str]) -> str:
        if not uid:
            return "unknown"
        if uid in user_cache:
            return user_cache[uid]
        try:
            info = client.users_info(user=uid)
            name = info["user"]["profile"].get("display_name") or info["user"]["real_name"]
        except SlackApiError:
            name = uid
        user_cache[uid] = name
        return name

    messages = []
    for m in raw:
        if m.get("subtype") in {"channel_join", "channel_leave", "bot_message"}:
            continue
        ts = m.get("ts")
        if ts in skip_ts:
            continue
        entry = {"user": username(m.get("user")), "text": m.get("text", ""),
                 "ts": ts, "thread_replies": []}
        if m.get("thread_ts") and m.get("reply_count", 0) > 0:
            try:
                thread = client.conversations_replies(channel=SLACK_CHANNEL_ID, ts=m["thread_ts"])
                for r in thread.get("messages", [])[1:]:
                    entry["thread_replies"].append({
                        "user": username(r.get("user")),
                        "text": r.get("text", ""),
                    })
            except SlackApiError:
                pass
        messages.append(entry)
    messages.reverse()
    return messages


# ─── LLM extraction ────────────────────────────────────────────────
EXTRACTOR_PROMPT = """You are a task extraction assistant. Read the Slack messages below and identify
actionable coding tasks. Ignore chatter, questions, and status updates that are not requests for work.

Each input line starts with [user | ts] so you can attribute tasks. Copy the `ts` value into `source_ts`.

Return ONLY a JSON array (no prose, no code fences):
[
  {"title": "...", "description": "...", "repo": null,
   "priority": "low|normal|high|urgent",
   "acceptance_criteria": ["..."],
   "source_user": "...", "source_ts": "..."}
]
If no actionable tasks, return [].
"""


def extract_tasks(messages: list[dict], model: str = LLM_MODEL) -> list[Task]:
    if not messages:
        return []
    lines = []
    for m in messages:
        lines.append(f"[{m['user']} | {m.get('ts','?')}] {m['text']}")
        for r in m.get("thread_replies", []):
            lines.append(f"  - [{r['user']}] {r['text']}")
    resp = tracked_completion(
        model=model, purpose="extract",
        messages=[
            {"role": "system", "content": EXTRACTOR_PROMPT},
            {"role": "user", "content": "Slack messages:\n\n" + "\n".join(lines)},
        ],
        temperature=0.2,
        response_format={"type": "json_object"}
        if "gemini" in model or "groq" in model else None,
    )
    raw = resp["choices"][0]["message"]["content"].strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        error("extract.parse_failed", raw=raw[:400])
        return []
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                data = v
                break
    fallback_ts = messages[-1].get("ts") if messages else None
    out = []
    for item in data:
        try:
            t = Task(**item)
            if not t.source_ts:
                t.source_ts = fallback_ts
            out.append(t)
        except Exception:
            continue
    return out


# ─── Task quality gate ────────────────────────────────────────────
FORBIDDEN_HINTS = re.compile(
    r"(?i)\b(prod(uction)?\s+(db|database|secret)s?|"
    r"aws\s+key|api\s+secret|password\s+for)\b"
)


def validate_task(task: dict) -> tuple[bool, str]:
    """Pre-flight check before spending LLM budget. Returns (ok, reason)."""
    title = (task.get("name") or "").strip()
    desc = (task.get("description") or "").strip()
    if not title:
        return False, "empty title"
    if len(desc) < MIN_TASK_DESC_CHARS:
        return False, f"description too short (<{MIN_TASK_DESC_CHARS} chars)"
    if FORBIDDEN_HINTS.search(f"{title}\n{desc}"):
        return False, "task references production secrets/credentials"
    return True, "ok"


# ─── ClickUp ──────────────────────────────────────────────────────
def upload_to_clickup(tasks: list[Task]) -> list[dict]:
    if not tasks:
        return []
    state = load_state()
    seen = set(state["seen_slack_ts"])
    url = f"https://api.clickup.com/api/v2/list/{CLICKUP_LIST_ID}/task"
    headers = {"Authorization": CLICKUP_TOKEN, "Content-Type": "application/json"}
    created = []
    with httpx.Client(timeout=30) as client:
        for t in tasks:
            if t.source_ts and t.source_ts in seen:
                continue
            desc = t.description
            if t.acceptance_criteria:
                desc += "\n\n**Acceptance criteria:**\n" + "\n".join(f"- {c}" for c in t.acceptance_criteria)
            if t.repo:
                desc += f"\n\n**Repo:** {t.repo}"
            if t.source_user:
                desc += f"\n\n**Requested by:** {t.source_user}"
            if t.source_ts:
                desc += f"\n\n**Slack ts:** {t.source_ts}"
            payload = {"name": t.title, "description": desc,
                       "priority": CLICKUP_PRIORITY.get(t.priority.lower(), 3),
                       "tags": ["agent-generated"]}
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 300:
                error("clickup.create_failed", status=resp.status_code, body=resp.text[:400])
                continue
            created.append(resp.json())
            if t.source_ts:
                seen.add(t.source_ts)
            time.sleep(0.3)
    state["seen_slack_ts"] = list(seen)
    max_ts = max((t.source_ts for t in tasks if t.source_ts), default=None)
    if max_ts and (not state.get("last_slack_ts") or max_ts > state["last_slack_ts"]):
        state["last_slack_ts"] = max_ts
    save_state(state)
    return created


def get_pending_clickup_tasks() -> list[dict]:
    url = f"https://api.clickup.com/api/v2/list/{CLICKUP_LIST_ID}/task"
    with httpx.Client(timeout=30) as client:
        resp = client.get(url,
                          headers={"Authorization": CLICKUP_TOKEN},
                          params={"archived": "false", "order_by": "created", "reverse": "false"})
        resp.raise_for_status()
    blocked = set(load_state().get("blocked_tasks", []))
    pending = []
    for t in resp.json().get("tasks", []):
        status = (t.get("status") or {}).get("status", "").lower()
        tags = {tag.get("name") for tag in t.get("tags", [])}
        if status in OPEN_STATUSES and "agent-generated" in tags and t["id"] not in blocked:
            pending.append(t)
    return pending


def update_clickup_status(task_id: str, status: str) -> None:
    with httpx.Client(timeout=30) as client:
        client.put(f"https://api.clickup.com/api/v2/task/{task_id}",
                   headers={"Authorization": CLICKUP_TOKEN, "Content-Type": "application/json"},
                   json={"status": status})


# ─── Repo prep ────────────────────────────────────────────────────
def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "task"


def _git_push(repo_path: Path, *args: str) -> None:
    result = subprocess.run(["git", "push", *args], cwd=repo_path,
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"git push failed: {result.stderr.strip()}")


def prepare_repo(repo_name: str, task_id: str, task_title: str) -> tuple[Path, str, str]:
    repo_path = REPO_BASE_DIR / repo_name
    remote_url = f"https://{GITHUB_TOKEN}@github.com/{GITHUB_OWNER}/{repo_name}.git"
    if not repo_path.exists():
        Repo.clone_from(remote_url, repo_path)
    repo = Repo(repo_path)
    base_branch = None
    remote_refs = {r.name for r in repo.refs}
    local_branches = {b.name for b in repo.branches}
    for candidate in ("main", "master"):
        if candidate in local_branches or f"origin/{candidate}" in remote_refs:
            base_branch = candidate
            break
    if not base_branch:
        base_branch = "main"
    try:
        repo.git.checkout(base_branch)
        try:
            repo.git.pull("origin", base_branch)
        except GitCommandError:
            pass
    except GitCommandError:
        if not repo.head.is_valid():
            (repo_path / "README.md").write_text(f"# {repo_name}\n")
            repo.git.add("README.md")
            repo.git.commit("-m", "chore: initialize repo")
            repo.git.branch("-M", base_branch)
            _git_push(repo_path, "--set-upstream", "origin", base_branch)
        else:
            repo.git.checkout("-b", base_branch)
            _git_push(repo_path, "--set-upstream", "origin", base_branch)
    branch = f"agent/{task_id}-{_slugify(task_title)}"
    if branch in [b.name for b in repo.branches]:
        repo.git.checkout(branch)
    else:
        repo.git.checkout("-b", branch)
    return repo_path, branch, base_branch


# ─── Coder (Aider) ────────────────────────────────────────────────
def _detect_stack(repo_path: Path) -> str:
    if (repo_path / "package.json").exists():
        try:
            pkg = json.loads((repo_path / "package.json").read_text())
            deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
            if "vitest" in deps:
                return "vitest"
            if "jest" in deps:
                return "jest"
            return "npm"
        except Exception:
            return "npm"
    if any((repo_path / p).exists() for p in ("pytest.ini", "pyproject.toml", "tests", "setup.py")):
        return "pytest"
    if (repo_path / "go.mod").exists():
        return "gotest"
    if (repo_path / "Cargo.toml").exists():
        return "cargotest"
    return "unknown"


def _list_test_files(repo_path: Path) -> list[str]:
    """Enumerate existing test files so reviewer can detect deletions."""
    patterns = ("**/*.test.*", "**/*.spec.*", "**/test_*.py", "**/tests/**/*.py",
                "**/*_test.go", "**/tests/*.rs")
    out: set[str] = set()
    for pat in patterns:
        for p in repo_path.glob(pat):
            if p.is_file() and ".git" not in p.parts:
                out.add(str(p.relative_to(repo_path)))
    return sorted(out)


def _aider_env() -> dict:
    env = os.environ.copy()
    if os.getenv("GEMINI_API_KEY"):
        env["GEMINI_API_KEY"] = os.getenv("GEMINI_API_KEY")
        env["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")
    env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
    return env


def _build_aider_message(task: dict, stack: str) -> str:
    name = task.get("name", "")
    desc = (task.get("description") or "").strip()
    ac_match = re.search(r"\*\*Acceptance criteria:\*\*\n((?:- .+\n?)+)", desc)
    acceptance = ac_match.group(1).strip() if ac_match else ""
    stack_note = f" (detected: **{stack}**)" if stack != "unknown" else ""
    parts = [f"# Task: {name}", "", desc]
    if acceptance:
        parts += ["", "## Acceptance criteria", acceptance]
    parts += [
        "",
        "## Tests (required)",
        f"- Write tests for every new behavior{stack_note}.",
        "- Do not delete existing tests.",
        "- Run the test suite; do not finish until it is green.",
    ]
    return "\n".join(parts)


def run_coding_agent(repo_path: Path, task: dict, model: str = CODER_MODEL) -> bool:
    stack = _detect_stack(repo_path)
    message = _build_aider_message(task, stack)
    if "/" in model:
        provider, name = model.split("/", 1)
        aider_model = f"{provider}/{name}" if provider in {"gemini", "groq", "openai"} else \
                      (f"ollama_chat/{name}" if provider == "ollama" else name)
    else:
        aider_model = model
    cmd = [
        "aider", "--model", aider_model,
        "--yes-always", "--no-auto-commits",
        "--no-check-update", "--no-analytics",
        "--auto-test",
        "--map-tokens", str(AIDER_MAP_TOKENS),
        "--map-refresh", "auto",
        "--message", message,
    ]
    test_cmd = TEST_CMDS.get(stack)
    if test_cmd:
        cmd += ["--test-cmd", test_cmd]
    event("coder.start", task_id=task.get("id"), model=aider_model, stack=stack)
    result = subprocess.run(cmd, cwd=repo_path, capture_output=True, text=True,
                            timeout=1800, env=_aider_env())
    if result.returncode != 0:
        error("coder.failed", task_id=task.get("id"), stderr=result.stderr[-1000:])
        return False
    repo = Repo(repo_path)
    if repo.is_dirty(untracked_files=True):
        repo.git.add(A=True)
        repo.git.commit("-m", f"agent: {task['name']}")
        event("coder.committed", task_id=task.get("id"))
        return True
    event("coder.no_changes", task_id=task.get("id"))
    return False


# ─── Reviewer ─────────────────────────────────────────────────────
REVIEWER_PROMPT = """You are a senior code reviewer. Independently evaluate the diff below.

Do NOT assume the coder was right. Actively check for:
- Missing tests for new behavior.
- Deleted or weakened existing tests (compare "existing tests" list vs diff).
- Broken imports, half-implemented functions, obvious correctness bugs.
- Security issues (leaked secrets, injection, unsanitized input).

Respond ONLY with JSON:
{"verdict": "approve" | "request_changes" | "reject",
 "reason": "one sentence",
 "issues": ["specific issue", ...]}
"""


def _run_tests(repo_path: Path, stack: str) -> tuple[bool, str]:
    cmd = TEST_CMDS.get(stack)
    if not cmd:
        return True, "(no test framework — skipped)"
    result = subprocess.run(cmd, cwd=repo_path, shell=True,
                            capture_output=True, text=True, timeout=600)
    return result.returncode == 0, (result.stdout + "\n" + result.stderr)[-3000:]


def _get_diff(repo_path: Path, base_branch: str) -> str:
    result = subprocess.run(["git", "diff", f"origin/{base_branch}...HEAD"],
                            cwd=repo_path, capture_output=True, text=True)
    return result.stdout


def review_changes(repo_path: Path, task: dict, base_branch: str,
                   model: str = REVIEWER_MODEL) -> dict:
    stack = _detect_stack(repo_path)
    passed, output = _run_tests(repo_path, stack)
    diff = _get_diff(repo_path, base_branch)[:30000]
    existing_tests = _list_test_files(repo_path)
    user_msg = (
        f"# Task\n{task.get('name','')}\n\n{task.get('description','')}\n\n"
        f"# Existing tests (pre-diff, do not delete)\n"
        + ("\n".join(f"- {t}" for t in existing_tests) or "(none)") + "\n\n"
        f"# Test results\nPassed: {passed}\n\n```\n{output}\n```\n\n"
        f"# Diff\n```diff\n{diff}\n```"
    )
    resp = tracked_completion(
        model=model, purpose="review", task_id=task.get("id"),
        messages=[{"role": "system", "content": REVIEWER_PROMPT},
                  {"role": "user", "content": user_msg}],
        temperature=0.1,
        response_format={"type": "json_object"}
        if "gemini" in model or "groq" in model else None,
    )
    raw = resp["choices"][0]["message"]["content"].strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError:
        verdict = {"verdict": "approve", "reason": "parse fallback", "issues": []}
    if not passed and verdict.get("verdict") == "approve":
        verdict = {"verdict": "request_changes",
                   "reason": "Tests failed",
                   "issues": [output[-500:]]}
    event("review.verdict", task_id=task.get("id"),
          verdict=verdict.get("verdict"), reason=verdict.get("reason"))
    return verdict


def apply_reviewer_feedback(repo_path: Path, task: dict, verdict: dict) -> bool:
    issues = "\n".join(f"- {i}" for i in verdict.get("issues", []))
    followup = (f"# Reviewer feedback on: {task.get('name','')}\n\n"
                f"Fix these:\n{issues}\n\nReason: {verdict.get('reason','')}")
    return run_coding_agent(repo_path, {**task, "description": followup})


# ─── PR + notify ──────────────────────────────────────────────────
def find_existing_pr(repo_path: Path, branch: str) -> Optional[str]:
    """Return URL of an already-open PR for `branch`, or None."""
    result = subprocess.run(
        ["gh", "pr", "list", "--head", branch, "--state", "open",
         "--json", "url", "--limit", "1"],
        cwd=repo_path, capture_output=True, text=True,
    )
    if result.returncode != 0:
        return None
    try:
        items = json.loads(result.stdout or "[]")
        return items[0]["url"] if items else None
    except (json.JSONDecodeError, KeyError, IndexError):
        return None


def open_pr(repo_path: Path, branch: str, base_branch: str, task: dict) -> Optional[str]:
    _git_push(repo_path, "--set-upstream", "origin", branch)

    # Idempotent: reuse an already-open PR if one exists for this branch
    existing = find_existing_pr(repo_path, branch)
    if existing:
        event("pr.reused", task_id=task.get("id"), url=existing)
        return existing

    body = (f"{task.get('description','')}\n\n---\n"
            f"ClickUp: {task.get('url','')}\n"
            f"Generated by programbot.")
    result = subprocess.run(
        ["gh", "pr", "create", "--base", base_branch, "--head", branch,
         "--title", f"[agent] {task['name']}", "--body", body],
        cwd=repo_path, capture_output=True, text=True,
    )
    if result.returncode != 0:
        error("pr.create_failed", task_id=task.get("id"), stderr=result.stderr[-500:])
        return None
    url = result.stdout.strip().splitlines()[-1]
    event("pr.created", task_id=task.get("id"), url=url)
    return url


def notify_owner(task: dict, pr_url: Optional[str], success: bool, note: str = "") -> None:
    if not SLACK_OWNER_USER_ID:
        return
    client = _slack_client()
    dm = client.conversations_open(users=SLACK_OWNER_USER_ID)
    icon = "OK" if success else "WARN"
    text = f"[{icon}] *{task['name']}*\nClickUp: {task.get('url','n/a')}\nPR: {pr_url or 'not opened'}\n"
    if note:
        text += f"\n_{note}_"
    client.chat_postMessage(channel=dm["channel"]["id"], text=text)
    event("notify.sent", task_id=task.get("id"), success=success)


# ─── Repo routing ────────────────────────────────────────────────
REPO_HINT_RE = re.compile(r"\*\*Repo:\*\*\s*([A-Za-z0-9._-]+)")


def extract_repo_from_task(task: dict) -> Optional[str]:
    desc = task.get("description") or ""
    m = REPO_HINT_RE.search(desc)
    return m.group(1) if m else DEFAULT_REPO


# ─── Ingestion pipeline ──────────────────────────────────────────
def ingest_pipeline(hours_back: int = 24) -> dict:
    state = load_state()
    msgs = fetch_slack_messages(hours_back=hours_back,
                                oldest_ts=state["last_slack_ts"],
                                skip_ts=set(state["seen_slack_ts"]))
    tasks = extract_tasks(msgs)
    created = upload_to_clickup(tasks)
    result = {"messages": len(msgs), "tasks": len(tasks), "created": len(created)}
    event("ingest.done", **result)
    return result
