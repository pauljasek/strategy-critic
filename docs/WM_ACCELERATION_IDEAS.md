# World-Model (MoP-JEPA) Acceleration Roadmap

All world-model acceleration extensions are **1-flag ablatable** and strictly obey the **Real-Data Boundary**:
- **Strictly Real-Data Only:** Feasibility Ensemble ($\hat{d}_e$), Contrastive Action Lift ($f_\psi, f_0$), elite archive promotion, and per-profile attribution telemetry NEVER consume imagined transitions.
- **Mixed Real+Imagined Critic Training:** Real replay transitions are always retained alongside any imagined Critic coverage transitions.

## Status of World-Model Acceleration Ideas

| # | Idea | Generality | Status | Flag(s) / Module |
|---|---|---|---|---|
| 1 | **Skill Imagination (`hindsight` / `backprop`)** — unroll short $1\text{–}k$ branches in frozen MoP-JEPA to generate extra $\gamma^\Delta$-weighted WGCSL pairs (or backprop arrival error for continuous actions) for $\pi_\theta$ only | High (discrete + continuous) | **Implemented & Validated** (`CartPole` IQM 500 at 82.5K steps; `Hopper` bestEval 775 at 66K steps) | `--skill-imag-mode {none,hindsight,backprop,both}`, `--skill-imag-weight`, `--skill-imag-wm-thresh` ([`skill_layer.py`](../skill_layer.py)) |
| 2 | **Jumpy Macro Predictor** — distill $(z_\tau, \Delta z_\tau) \mapsto (\hat{z}_{\tau+k}, \hat{r}_{\text{macro}}, \hat{c}_{\text{macro}}, \sigma_{\text{WM}})$ strictly from real `MacroTransition`s to bypass inner micro-step unrolls | High (task-agnostic) | **Implemented, Testing Next** | `JumpyMacroPredictor` ([`wm_acceleration.py`](../wm_acceleration.py)), `--jumpy-members`, `--jumpy-lr` |
| 3 | **Strategy Rehearsal ($A_\phi$) + Trajectory-Level Diversity** — short $H$-step Critic-bootstrapped macro rollouts for direct $A_\phi$ gradients + `novel-basin` divergence over imagined state trajectories $\hat{z}_{1:H}$ | High (task-agnostic) | **Implemented, Testing Next (1-variable A/B)** | `--wm-rehearsal-horizon H`, `--traj-diversity` ([`wm_acceleration.py`](../wm_acceleration.py)) |
| 4 | **Rehearsal Candidate Screening** — score `M x rollouts_per_profile` candidates per dial profile via short jumpy rollouts before spending real env steps | High (task-agnostic) | **Implemented, Deferred for 1-var A/B** | `--screen-candidates-mult M` ([`wm_acceleration.py`](../wm_acceleration.py)) |
| 5 | **Critic ($Q$) Weight Coverage** — roll out varied MLPs (random, Architect, perturbed elites) on short imagined macro branches to broaden weight-graph coverage alongside real replay | High (task-agnostic) | **Implemented, Deferred for 1-var A/B** | `--critic-coverage-weight`, `--critic-coverage-every` ([`wm_acceleration.py`](../wm_acceleration.py)) |
| 6 | **World-Model Curiosity ($\sigma_{\text{WM}}$)** — expose ensemble predictor disagreement to exploratory Architect profiles to close world-model blind spots | High (task-agnostic) | **Implemented, Deferred for 1-var A/B** | `--wm-curiosity-scale` ([`wm_acceleration.py`](../wm_acceleration.py)) |
| 7 | **Micro-Step MoP-JEPA Rehearsal** — unroll Strategy + Skill directly inside MoP-JEPA `imagine_step_full` without jumpy distillation | High (slower on CPU) | **Helper Implemented, Deferred** | `rehearse_strategies_micro` ([`wm_acceleration.py`](../wm_acceleration.py)) |
| 8 | **Crash Rewinding** — branch from replay states shortly before real failures (`done == 1`) to test recovery paths | Env-dependent (best for crash/termination tasks like LunarLander; less applicable to non-terminating tasks) | **Deferred (not enabled by default)** | `sample_crash_rewind_states` ([`mop_jepa.py`](../mop_jepa.py)) |

## Recommended Testing Order (1-Variable-at-a-Time)
1. **Pass A (Next):** `Jumpy Strategy Rehearsal + Trajectory-Level Diversity` (`--wm-rehearsal-horizon 2`) vs. plain single-step $Q$ baseline on `LunarLanderContinuous-v3` (windy) and `Hopper-v5`.
2. **Pass B:** Add `Rehearsal Candidate Screening` (`--screen-candidates-mult 3`) on top of Pass A.
3. **Pass C:** Add `Critic Weight Coverage` (`--critic-coverage-weight 0.25`) and/or `World-Model Curiosity` (`--wm-curiosity-scale 0.3`).
4. **Deferred:** Only revisit `Crash Rewinding` or `Micro-Step Rehearsal` if telemetry shows terminal-failure blind spots or jumpy-model approximation error.
