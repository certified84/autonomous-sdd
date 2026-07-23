# autonomous-sdd

Autonomous software-delivery agent. Every morning at 7AM it:

1. Pulls Slack messages from a channel
2. Uses an LLM to extract actionable coding tasks
3. Creates ClickUp tickets for each task
4. Picks tasks one at a time, clones the target repo, runs a coding agent (Aider)
5. Opens a PR, DMs the owner with the PR link

## Status

Phase 1 (Slack → ClickUp) is functional. Phase 2 (repo → Aider → PR → notify) is wired but untested end-to-end.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in the values
```

See `.env.example` for every variable and how to get it.

Additional prerequisites for phase 2:

- `ollama serve` running (if using a local model), and `ollama pull <model>`
- `gh auth login` (GitHub CLI authenticated)
- `pip install aider-chat gitpython`

## Usage

Open `slack_to_clickup.ipynb` and run cells top-to-bottom.

- **Cells 1–8:** Phase 1 (Slack → tasks → ClickUp)
- **Cells 9+:** Phase 2 (fetch pending tickets → code → PR → notify)
- `daily_run()` is the entry point that will eventually be scheduled.

State (Slack cursor + dedup set) is persisted to `state.json`. Delete it to start fresh.

## Architecture

See conversation history / architecture doc for the full plan: LangGraph orchestrator, LiteLLM model router, APScheduler for the 7AM trigger.
