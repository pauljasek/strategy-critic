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

## Strategy Critic: Core Vision & Architectural Rules (MANDATORY)

Read this section before making any architectural, algorithmic, or hyperparameter change. Do NOT optimize for short-term `LunarLander` hacks that violate generality or hollow out the framework.

### 1. The Four Core Pillars (Never Hollow Out)
1. **High-Capacity Modular `StrategyGraph`:** The policy graph must scale to complex, multi-phase, multi-axis strategies (64–256+ nodes, 15K–60K+ structured parameters via sparse top-k routing, low-rank edges, micro-expert nodes, and strategy registers). Do NOT assume a 3-node constant-action FSM is the target ceiling just because `LunarLander` can be solved with few nodes.
2. **Decoder-Free World-Motor Substrate:** Keep the World Model ($W_\theta$) and multi-step imagination (`H > 0`) as core components. Do NOT drop the World Model to turn the repo into model-free RL (`H = 0` is permitted strictly as a temporary read-only/1-flag diagnostic, never as the target architecture).
3. **Behavioral Strategy Critic:** Evaluate strategies over multi-step rollouts inside $W_\theta$ and project credit/blame onto nodes and edges (`NodeBlame`, `EdgeBlame`).
4. **Forward-Pass `StrategyArchitect` ($A_\phi$):** `A_phi` may be trained with gradient ascent upstream, but in `architect_only` mode, **never run post-generation gradient ascent (Adam) on emitted strategy graphs**. Scale `A_phi` to large graphs via blame-indexed working sets and sparse masked node patching—not dense noise across all parameters.

### 2. Non-Negotiable Technical Invariants
- **Strictly Decoder-Free:** Never add an observation reconstruction decoder (`obs_dec`). Ground representations via multi-step latent dynamics (`SimNorm` EMA JEPA), symlog two-hot rewards, balanced continuations, and value prediction so the architecture transfers cleanly to noisy and pixel environments.
- **Strictly Seed-Free Training:** Never pass a `seed` argument to `env.reset()` inside the training loop, replay collection, or UCB/LCB archiving. Assume the environment is a stochastic black box. Fixed seeds are allowed ONLY in external evaluation hooks.
- **No Environment-Specific Hacks:** Never hardcode task-specific observation indices, reward thresholds (e.g., `|r| > 20`), or fixed return margins (e.g., `- 40.0`) inside core training/selection logic. Use scale-free mechanisms (symlog two-hot, empirical-Bayes LCB/UCB, episode-end tail sampling).
- **Preserve POMDP & Pixel Scalability:** Keep recurrent belief `m_t` intact (never strip `m_t` out of policies/substrates) and keep the encoder interface cleanly swappable between MLP (vectors) and CNN (pixels).

### 3. Engineering & Experimentation Discipline
- **1-Variable-at-a-Time Ablations:** Keep new architectural components 1-flag ablatable so every gain or regression can be causally attributed.
- **Standardized Reporting:** Always report fixed-seed external evals (`16` ID + `16` OOD seeds) indexed by **real environment steps** (`25K, 50K, 75K, 100K, 150K...`), including **IQM**, **Mean ± SE**, **landing/success rate**, and **active node utilization**—never cherry-pick a single lucky iteration peak.
- **Checkpointing & Tests:** Any change to graph, critic, world model, architect, or racing state must include fast unit tests in `tests/` verifying gradient flow, zero-Adam guards (for `architect_only`), zero training-seed coupling, and bit-exact `--ckpt-every` / `--resume-ckpt` parity.
- **Daemon Runs for Long Jobs:** Launch long CPU training runs (`> 5 min`) in background daemon mode with periodic checkpointing so they are never truncated by tool timeouts.

- **Master plan:** Full roadmap/milestones live in `docs/MASTER_PLAN.md`; read it before architectural work.
