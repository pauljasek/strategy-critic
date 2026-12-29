# Agent Operating Guidelines

## Core Design Principles
- **Simple, elegant, powerful, scalable, and generalizable:** Prioritize clean, unified, principled architectures over brittle patches, ad-hoc heuristics, or environment-specific hacks.
- **Avoid hyperparameter tuning spirals and loss-term bloat:** Minimize extra loss components, magic weights, and fragile schedules. Only add a loss term or tuning knob when empirically proven necessary for performance—and prefer self-normalizing, scale-invariant, or structural fixes that generalize across tasks without per-env retuning.

## Core Efficiency Principles
- **Favor local CPU over tokens:** Offload data processing, log parsing, evaluation aggregation, and diagnostics to local Python/shell scripts rather than reasoning over raw outputs in context.
- **Favor files over session context:** Persist plans, requirements, task status, benchmark tables, and ablation results to repository files (e.g., `docs/TRACKER.md`, JSON summaries) instead of carrying state across long chat turns. Reference file paths rather than re-summarizing contents in chat.
- **Script repetitive workflows:** Put recurring benchmarks, ablations, plotting/analysis, and verification checks into reusable scripts under `scripts/`. Emit concise, machine-readable summaries (`summary.json` + one-line table rows).
- **Avoid polling and status-check token burn:** Never poll running jobs in loops. Launch long-running tasks asynchronously, rely on completion notifications, timeouts, or post-run hooks/callbacks, and print structured end-of-run summaries so a single read suffices.

## Repo & Workflow Conventions
- **Tracker as source of truth:** Keep `docs/TRACKER.md` updated with task IDs, benchmark metrics vs. baselines, ablation decisions, and deferred experiments.
- **Mixed ablation results:** When an ablation shows mixed trade-offs (helps harder/complex tasks while hurting simpler ones), do not blindly prune — log a task in `docs/TRACKER.md` to investigate a win-win design with minimal downside on simpler tasks (modest compute overhead is acceptable when it unlocks harder environments).
- **Environment:** Use `.venv/bin/python` for all runs and `.venv/bin/python -m pytest` to verify changes before committing.
- **Artifacts & Git:** Never commit `checkpoints/`, `*.pt`, runtime logs, or local agent tracking files (`docs/TRACKER.md`) — `.gitignore` excludes them. Keep Git constantly updated: commit and push verified code/config changes (including `AGENTS.md`) to the active feature branch (never `main`) after every major update once `pytest` passes.
