"""Unit tests for pure functions in orchestrator.pipeline.

Anything touching the network (Slack, ClickUp, git, subprocess) is out of scope
for tier-1 tests.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orchestrator import pipeline as p


# ─── _slugify ─────────────────────────────────────────────────────
class TestSlugify:
    def test_basic(self):
        assert p._slugify("Fix Login Bug") == "fix-login-bug"

    def test_strips_punctuation(self):
        assert p._slugify("Fix! the login (bug)?") == "fix-the-login-bug"

    def test_collapses_runs(self):
        assert p._slugify("hello    world---foo") == "hello-world-foo"

    def test_trims_leading_trailing_dashes(self):
        assert p._slugify("---foo bar---") == "foo-bar"

    def test_empty_falls_back(self):
        assert p._slugify("") == "task"
        assert p._slugify("!!!") == "task"

    def test_truncates_to_max_len(self):
        long = "a" * 100
        assert p._slugify(long, max_len=10) == "a" * 10

    def test_truncation_drops_trailing_dash(self):
        # After truncation, no leading/trailing dashes
        assert p._slugify("word-" * 20, max_len=10).rstrip("-") == \
               p._slugify("word-" * 20, max_len=10)


# ─── _detect_stack ────────────────────────────────────────────────
class TestDetectStack:
    def test_unknown_empty_dir(self, tmp_path: Path):
        assert p._detect_stack(tmp_path) == "unknown"

    def test_pytest_via_tests_dir(self, tmp_path: Path):
        (tmp_path / "tests").mkdir()
        assert p._detect_stack(tmp_path) == "pytest"

    def test_pytest_via_pyproject(self, tmp_path: Path):
        (tmp_path / "pyproject.toml").write_text("")
        assert p._detect_stack(tmp_path) == "pytest"

    def test_vitest_over_npm(self, tmp_path: Path):
        (tmp_path / "package.json").write_text(json.dumps({
            "devDependencies": {"vitest": "^1.0.0"}
        }))
        assert p._detect_stack(tmp_path) == "vitest"

    def test_jest_over_npm(self, tmp_path: Path):
        (tmp_path / "package.json").write_text(json.dumps({
            "dependencies": {"jest": "^29"}
        }))
        assert p._detect_stack(tmp_path) == "jest"

    def test_plain_npm(self, tmp_path: Path):
        (tmp_path / "package.json").write_text(json.dumps({"name": "app"}))
        assert p._detect_stack(tmp_path) == "npm"

    def test_gotest(self, tmp_path: Path):
        (tmp_path / "go.mod").write_text("module x")
        assert p._detect_stack(tmp_path) == "gotest"

    def test_cargotest(self, tmp_path: Path):
        (tmp_path / "Cargo.toml").write_text("[package]")
        assert p._detect_stack(tmp_path) == "cargotest"

    def test_malformed_package_json_falls_back_to_npm(self, tmp_path: Path):
        (tmp_path / "package.json").write_text("{not json")
        assert p._detect_stack(tmp_path) == "npm"


# ─── validate_task ────────────────────────────────────────────────
class TestValidateTask:
    def test_empty_title_rejected(self):
        ok, reason = p.validate_task({"name": "", "description": "x" * 100})
        assert not ok
        assert "title" in reason.lower()

    def test_short_description_rejected(self):
        ok, reason = p.validate_task({"name": "Fix", "description": "too short"})
        assert not ok
        assert "short" in reason.lower()

    def test_good_task_passes(self):
        ok, reason = p.validate_task({
            "name": "Fix login redirect",
            "description": "The login button silently fails on Safari when cookies are blocked.",
        })
        assert ok
        assert reason == "ok"

    def test_prod_secret_rejected(self):
        ok, reason = p.validate_task({
            "name": "Debug login",
            "description": "Please share the production database password so I can test locally.",
        })
        assert not ok
        assert "secret" in reason.lower() or "credential" in reason.lower()

    def test_aws_key_rejected(self):
        ok, _ = p.validate_task({
            "name": "Rotate creds",
            "description": "Need the aws key for the s3 bucket to finish this integration.",
        })
        assert not ok

    def test_word_boundary_no_false_positive(self):
        # "password" alone (not "password for X") shouldn't trigger
        ok, _ = p.validate_task({
            "name": "Add password field to signup form",
            "description": "The signup form should include a password input with a strength meter.",
        })
        assert ok


# ─── extract_repo_from_task ───────────────────────────────────────
class TestExtractRepoFromTask:
    def test_extracts_from_description_hint(self):
        task = {"description": "Fix stuff.\n\n**Repo:** my-service"}
        assert p.extract_repo_from_task(task) == "my-service"

    def test_falls_back_to_default(self, monkeypatch):
        monkeypatch.setattr(p, "DEFAULT_REPO", "fallback-repo")
        task = {"description": "No repo mentioned."}
        assert p.extract_repo_from_task(task) == "fallback-repo"

    def test_no_default_returns_none(self, monkeypatch):
        monkeypatch.setattr(p, "DEFAULT_REPO", None)
        assert p.extract_repo_from_task({"description": ""}) is None

    def test_hint_wins_over_default(self, monkeypatch):
        monkeypatch.setattr(p, "DEFAULT_REPO", "default-repo")
        task = {"description": "**Repo:** explicit-repo"}
        assert p.extract_repo_from_task(task) == "explicit-repo"

    def test_underscores_and_dots_allowed(self):
        task = {"description": "**Repo:** my_service.v2"}
        assert p.extract_repo_from_task(task) == "my_service.v2"


# ─── _build_aider_message ─────────────────────────────────────────
class TestBuildAiderMessage:
    def test_includes_title(self):
        msg = p._build_aider_message({"name": "Add auth", "description": "..."}, "pytest")
        assert "# Task: Add auth" in msg

    def test_includes_description(self):
        msg = p._build_aider_message(
            {"name": "x", "description": "Do the thing carefully."}, "pytest")
        assert "Do the thing carefully." in msg

    def test_test_section_always_present(self):
        msg = p._build_aider_message({"name": "x", "description": "y"}, "unknown")
        assert "## Tests (required)" in msg

    def test_stack_name_included_when_known(self):
        msg = p._build_aider_message({"name": "x", "description": "y"}, "vitest")
        assert "vitest" in msg

    def test_do_not_delete_tests_warning(self):
        msg = p._build_aider_message({"name": "x", "description": "y"}, "pytest")
        assert "do not delete" in msg.lower() or "not delete existing tests" in msg.lower()

    def test_acceptance_criteria_parsed(self):
        desc = ("Add feature.\n\n"
                "**Acceptance criteria:**\n"
                "- Button appears\n"
                "- Click submits form\n")
        msg = p._build_aider_message({"name": "x", "description": desc}, "pytest")
        assert "## Acceptance criteria" in msg
        assert "Button appears" in msg
        assert "Click submits form" in msg


# ─── retry counter + blocklist ────────────────────────────────────
class TestRetryCounter:
    def test_starts_at_zero(self):
        assert p.get_retry_count("task-1") == 0

    def test_increments(self):
        assert p.increment_retry("task-1") == 1
        assert p.get_retry_count("task-1") == 1
        assert p.increment_retry("task-1") == 2

    def test_blocks_at_max(self, monkeypatch):
        monkeypatch.setattr(p, "MAX_TASK_RETRIES", 2)
        p.increment_retry("task-1")
        assert not p.is_blocked("task-1")
        p.increment_retry("task-1")
        assert p.is_blocked("task-1")

    def test_clear_unblocks(self, monkeypatch):
        monkeypatch.setattr(p, "MAX_TASK_RETRIES", 1)
        p.increment_retry("task-x")
        assert p.is_blocked("task-x")
        p.clear_retries("task-x")
        assert not p.is_blocked("task-x")
        assert p.get_retry_count("task-x") == 0

    def test_independent_task_ids(self):
        p.increment_retry("a")
        p.increment_retry("a")
        p.increment_retry("b")
        assert p.get_retry_count("a") == 2
        assert p.get_retry_count("b") == 1


# ─── state persistence shape ──────────────────────────────────────
class TestStatePersistence:
    def test_load_state_defaults(self):
        s = p.load_state()
        assert s["last_slack_ts"] is None
        assert s["seen_slack_ts"] == []
        assert s["task_retries"] == {}
        assert s["blocked_tasks"] == []

    def test_save_state_caps_seen_list(self):
        many = [f"ts-{i}" for i in range(600)]
        p.save_state({"seen_slack_ts": many})
        s = p.load_state()
        assert len(s["seen_slack_ts"]) == 500
        # Keeps the most recent
        assert s["seen_slack_ts"][-1] == "ts-599"

    def test_save_state_dedups_seen(self):
        p.save_state({"seen_slack_ts": ["a", "b", "a", "c", "b"]})
        s = p.load_state()
        assert s["seen_slack_ts"] == ["a", "b", "c"]


# ─── extract_tasks robustness (no LLM call) ───────────────────────
class TestExtractTasksEdgeCases:
    def test_empty_messages_returns_empty(self):
        assert p.extract_tasks([]) == []
