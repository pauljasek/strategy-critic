# Strategy Critic: High-Capacity Architecture & Iteration Plan (v3)

## 1. Core Vision & Non-Negotiable Principles

**Strategy Critic** is designed to solve complex, stochastic, partially observable, and high-dimensional environments by treating policies as **structured, high-capacity, editable modular graphs** rather than opaque monolithic networks shaped only by myopic per-step action nudges ($\partial Q / \partial a$).

### The Four Pillars
1. **High-Capacity Modular `StrategyGraph`:** A policy is an inspectable, permutation-equivariant graph of addressable tactical modules (scaling cleanly to 64–256+ nodes and 15K–60K+ structured parameters) with sparse concurrent routing, micro-expert nodes, and internal strategy registers—capable of representing multi-phase, multi-axis strategies without collapsing into a tiny 3-node toy.
2. **Decoder-Free World-Motor Substrate:** A learned, decoder-free multi-step World Model ($W_\theta$) paired with a grounded Motor Substrate ($\Pi_\theta$) separates *strategic sequencing and mode composition* (inside `StrategyGraph`) from *predictive dynamics and closed-loop low-level reflexes* (inside the substrate).
3. **Behavioral Strategy Critic ($V_\psi$ + Multi-Step Rollouts + Node/Edge Blame):** Whole strategies are evaluated behaviorally over multi-step trajectories inside the World Model, projecting `TD(lambda)` advantages directly onto active nodes and edges (`NodeBlame`, `EdgeBlame`) rather than relying on brittle, overestimating 1-step `Q(z, a)` gradients.
4. **Surgical, Forward-Pass `StrategyArchitect` ($A_\phi$):** A hyper-actor that reads a focused blame-indexed working set of nodes plus failure traces, and emits sparse, surgical graph patches (or node splits) in $1\text{--}R$ forward passes—with **zero post-generation gradient ascent (Adam) on emitted graphs**.

### Non-Negotiable Framework Invariants
* **Strictly Decoder-Free:** Never add an observation reconstruction decoder (`obs_dec`). Representations must be grounded purely in dynamics, rewards, continuations, and values so the framework scales to noisy and pixel-based environments.
* **Strictly Seed-Free Training:** Never call `env.reset(seed=...)` inside the training loop. All training rollouts are unseeded black-box interactions. Fixed-seed deterministic suites exist strictly outside training for benchmarking.
* **Zero Post-Generation Adam on Emitted Graphs (in `architect_only`):** `A_phi` may be trained with gradient ascent upstream, but generating/revising a strategy must remain strictly forward-pass.
* **No Hollowing Out the Core Framework:** Do not strip out the World Model (`H = 0` model-free shortcuts), the Motor Substrate, or `StrategyArchitect` to chase short-term `LunarLander` scores. Fix broken components *inside* their framework slots.

---

## 2. Target Architecture: Scaling Capacity & Fixing Consolidation

### 2.1 High-Capacity Modular `StrategyGraph`
Replacing the flat 16-node constant-atom FSM (`rank = 0`, dense $M \times M$ edges) so the graph natively supports complex, multi-stage strategies:

* **Sparse Top-$k$ Concurrent Routing ($O(M)$):**
  * Scale default capacity to $M = 64$ (configurable up to `128–256+`) with **top-$k$ active routing ($k = 4\text{--}8$)** using straight-through or sparsemax weights over the top-$k$ scoring nodes.
  * *Why:* $M = 64, k = 4$ yields $>635,000$ active tactical combinations with $O(k)$ execution cost per step, avoiding both flat Voronoi prototype explosion and single-slot gradient bottlenecks.
* **Low-Rank / Sparse Transitions ($E$):**
  * Replace dense $E \in \mathbb{R}^{M \times M}$ with factorized edge embeddings $E = E_{\text{out}} E_{\text{in}}^\top$ ($r_e = 8\text{--}16$) or fixed-degree outgoing pointers (`d_out = 4–8`). Keeps edge parameters and Graphormer attention linear in $M$.
* **Bottleneck Micro-Expert Nodes (Zero-Init Residual):**
  * Replace static atoms $U_j$ and saturating dense $W_j$ with a well-conditioned low-rank residual MLP per node ($r = 4\text{--}8$):
    $$a_j(z_t, s_t) = U_j + B_j\,\text{SiLU}\!\big(\text{LN}(A_j [z_t, s_t])\big)$$
    with $B_j$ zero-initialized so every node starts clean and stable, then grows nonlinear local control capacity only where needed (~15K–60K modular parameters at $M = 64\text{--}128$).
* **Explicit Strategy Registers ($s_t \in \mathbb{R}^{16\text{--}32}$):**
  * Gated recurrent scratchpad updated strictly by the active top-$k$ nodes:
    $$s_{t+1} = (1 - g_t) \odot s_t + g_t \odot \Delta s_t$$
    Tracks *strategic intent, phase, and subgoal state* independently of passive environment belief $m_t$.
* **Utilization Balancing (Replacing `lambda_pars` Starvation):**
  * Drop aggressive entropy minimization (`lambda_pars`) that crushes 16+ nodes down to 2–3. Use a light MoE-style load/utilization regularizer (or allow dormant slots to wait for mitosis) so capacity stays alive.
* **Post-Mix Squashing:** Output $a_t = \tanh\!\big(\sum_{j \in \text{top-}k} p_{t,j} a_j(z_t, s_t)\big)$ (or latent motor intent $u_t$ when the Motor Substrate is active).
* **Optional Hierarchical Depth (Milestone 3+):** Stack a smaller **Macro-Graph** (`16–32` phase nodes emitting a goal/context vector $g_t$) over the **Micro-Graph** (`64–128` sparse top-$k$ tactical nodes) using the exact same graph primitive.

### 2.2 Decoder-Free Multi-Step World Model ($W_\theta$)
* **32-d `SimNorm` EMA Encoder:** $e_t = \text{SimNorm}(\text{Enc}_\theta(o_t))$ ($G = 8$ groups of $V = 4$ softmax dims) + EMA target $\text{Enc}_{\bar{\theta}}$. Preserves radial magnitude nonlinearly, avoids collapse without `obs_dec`, and swaps to a CNN for pixels with zero downstream changes.
* **Recurrent Belief:** $h_t = \text{GRU}(h_{t-1}, [e_t, a_{t-1}])$, $m_t = \tanh(W_m h_t)$, $z_t = [e_t, m_t]$.
* **Multi-Step Open-Loop Consistency ($H_{\text{train}} = 4\text{--}5$):**
  $$\mathcal{L}_{\text{WM}} = \sum_{k=1}^{H_{\text{train}}} \gamma_{\text{wm}}^{k-1} \Big[ \|\hat{e}_{t+k} - \text{sg}(e^{\text{ema}}_{t+k})\|_2^2 + \text{CE}_{\text{two-hot}}(\hat{r}_{t+k-1}, r_{t+k-1}) + \text{BCE}_{\text{bal}}(\hat{c}_{t+k-1}, c_{t+k-1}) + 0.1\,\mathcal{L}_{\text{KL}} \Big] + 0.1\,\|e_t - \text{sg}(e^{\text{ema}}_t)\|_2^2$$
  * **Symlog Two-Hot `rew_head`** + **`25%` Episode-End Tail Sampling** + **Balanced `cont_head`** directly fix `v2.2`'s `50–58` terminal reward MAE and `47–67%` terminal recall.
  * **Free $l_{\text{coord}}$ Anchor** ($\|e_t - \text{sg}(e^{\text{ema}}_t)\|^2$) keeps `StrategyGraph` keys $K$ stationary across iterations.

### 2.3 Behavioral Strategy Critic ($V_\psi(z)$ + Multi-Step Rollouts + Blame)
* **`LayerNorm` Symlog Two-Hot 5-Ensemble $V_\psi(z)$:** Replaces `PopArt-TQC Q(z, a)` + `V_zeta`. Eliminates `+74` OOD action overestimation, quantile collapse, and weak $|\partial Q/\partial a|$.
* **Multi-Step Strategy Evaluation ($H = 10\text{--}12$):** Roll out `StrategyGraph` inside $W_\theta$ for $H = 10\text{--}12$ steps with $\lambda$-returns bootstrapped by $V_\psi(\hat{z}_h)$. Evaluates multi-node transitions ($E, K, s_t$) rather than 4-step reflexes.
* **Explicit Per-Node & Per-Edge Blame:**
  $$\text{Occ}_j = \frac{1}{T}\sum_t p_{t,j}, \qquad \text{Blame}_j = \frac{\sum_t p_{t,j} A_t}{\sum_t p_{t,j} + \epsilon}, \qquad \text{EdgeBlame}_{ij} = \frac{\sum_t p_{t-1,i} p_{t,j} A_t}{\sum_t p_{t-1,i} p_{t,j} + \epsilon}$$

### 2.4 Surgical Sparse `StrategyArchitect` ($A_\phi$) & Real Consolidation
To scale $A_\phi$ cleanly to 15K–60K+ parameter graphs without catastrophic interference:
1. **Blame-Indexed Working Set ($K_{\text{ctx}} = 12\text{--}16$):** Regardless of whether $M = 64$ or $M = 512$, `A_phi` only attends over a focused working set: the worst-blamed active nodes, their direct graph neighbors, the top-performing active nodes, and `2–4` free/dormant slots.
2. **Sparse Masked Patching ($K_{\text{edit}} = 1\text{--}4$):** `A_phi` selects `1–4` target nodes from the working set and emits parameter deltas **strictly masked onto those nodes**. All other nodes remain bit-for-bit untouched.
3. **Zero-Regression Node Mitosis:** Allow `A_phi` (or a high-variance blame trigger) to split an overloaded node $j$ into two sibling nodes $(j_a, j_b)$ with identical micro-expert weights and slightly perturbed keys $K$. Behavior immediately post-split is unchanged (zero regression), and subsequent edits specialize the two halves.
4. **Advantage-Weighted Real Strategy Consolidation ($\mathcal{L}_{\text{cons}}$):** Score real replay trajectories with $V_\psi(z_t)$ to get advantages $A_t$, and consolidate high-advantage real breakthroughs (like `v2.2`'s unconsolidated `+244` buffer landings) directly into `StrategyGraph` / `A_phi` alongside $J_{\text{imag}}$:
   $$\mathcal{L}_{\text{cons}}(G) = \mathbb{E}_{\text{real}}\!\left[\sum_t \exp\!\left(\text{clip}\!\left(\frac{A_t}{\beta}\right)\right) \|\pi_G(z_t, p_{t-1}, s_{t-1}) - a_t^{\text{real}}\|_2^2\right]$$
5. **Decoupled Live Deployment + Seed-Free Archive:** Deploy the live policy (`6` noisy + `2` clean unseeded eps/iter) for dense on-policy data; feed the `2` clean unseeded eps/iter into the **seed-free UCB/LCB archive** strictly for `best_checkpoint`, `peer_G`, and `A_phi` parent selection—never snapping live optimization backward.

### 2.5 Grounded World-Motor Substrate (Milestone 2)
* **Primary — World-Model-Native Hindsight Subgoals:** Motor intent $u_t = \Delta e^*$ lives in $W_\theta$'s latent space. $\Pi_\theta(z_t, \Delta e^*) \to a_t$ is a hindsight inverse-dynamics controller trained by supervised learning on real transitions $(z_t, a_t, z_{t+k})$ ($k \in \{1..4\}$) using the World Model's deterministic prior delta $\hat{e}^{\text{det}}_{t+k} - e_t$ as the target (filtering out uncontrollable stochastic wind). Zero `I_theta` drift.
* **Fallback — Generational Compilation Ratchet:** Freeze $\Pi_\theta$ completely during strategy epochs; distill elite closed-loop reflexes into $\Pi_\theta$ only at discrete generation boundaries (e.g., every 40 iters) and re-anchor elites once.

---

## 3. Implementation & Iteration Roadmap

### Phase 0: 10-Minute Baseline Anchor (Zero Code Changes)
1. Evaluate `scratch/test_clean_online_rl_v3.py` on the standardized **16-seed `id15` / `ood20`** suite to establish a true multi-seed anchor.
2. Run a read-only forensic check on `v2_2_adam120.pt` / `v2_2_arch120.pt` (`q_spread`, `Q(z, a_land) - Q(z, a_rand)` on `+244` / `+189` buffer episodes) to log the exact `v2.2` failure signature before upgrading.

### Milestone 1: Consolidated Behavioral Engine + High-Capacity `StrategyGraph`
* **Implement:**
  1. `world_motor.py`: 32-d `SimNorm` EMA encoder + `GRU` belief + $H_{\text{train}} = 4$ multi-step consistency + symlog two-hot `rew_head` + `25%` tail-sampled balanced `cont_head` + $l_{\text{coord}}$.
  2. `strategy_critic.py`: `LayerNorm` symlog two-hot 5-ensemble $V_\psi(z)$ + $H = 10\text{--}12$ imagined $\lambda$-return + `NodeBlame` / `EdgeBlame`.
  3. `strategy_graph.py`: High-capacity modular `StrategyGraph` (`M = 64`, `top_k = 4`, `edge_rank = 8`, bottleneck `LN+SiLU` micro-expert `r = 8` with zero-init $B_j$, strategy registers `d_s = 16`, load-balancing regularizer). Keep `--graph-nodes 16 --top-k 16 --node-mlp-rank 0` as a 1-flag ablation to compare flat vs. high-capacity cleanly.
  4. `train_graph.py`: Add Advantage-Weighted Real Consolidation ($\mathcal{L}_{\text{cons}}$) + decoupled live deployment (`6` noisy + `2` clean unseeded) + seed-free UCB/LCB archive.
* **Validation Gate (`adam_only` first):**
  * Windy `LunarLanderContinuous-v3`: **`+150..+200` 16-seed `id15` IQM** (`> 70%` landing rate) and **`+80..+150` `ood20`** within `150K` steps.
  * WM terminal reward MAE `< 15`, terminal continuation recall `> 85%`.

### Milestone 2: Surgical Sparse `StrategyArchitect` ($A_\phi$, Zero Post-Gen Adam)
* **Implement:** Upgrade `strategy_architect.py` to blame-indexed working sets ($K_{\text{ctx}} = 16$), sparse masked patching ($K_{\text{edit}} = 2\text{--}4$), and optional zero-regression Node Mitosis, trained on `J_imag + L_cons` across diverse/imperfect archive parents.
* **Validation Gate:**
  * Matches or beats `adam_only` on 16-seed `id15` / `ood20` with zero post-gen Adam.
  * Positive `r_improve` ($R = 2$ vs. $R = 1$) and zero catastrophic regression on untouched nodes.

### Milestone 3: Grounded World-Motor Substrate & Complex Environments
* **Implement:** Attach World-Model-Native Hindsight Subgoals $\Pi_\theta(z_t, \Delta e^*)$ (or Generational Compilation Ratchet fallback).
* **Benchmarks (Config-Only Transfer):**
  1. **`BipedalWalkerHardcore-v3`** (`M = 64..128`, `300K–500K` steps): Primary stress test of high-capacity modular graphs + motor substrate.
  2. **Varying-Physics `LunarLander`** (randomized wind $\in [0, 20]$, turbulence $\in [0.5, 2.0]$, gravity $\in [-12, -8]$): Primary non-degenerate stress test of forward-pass `StrategyArchitect` adaptation.
  3. **True POMDP (velocity-masked `LunarLander`) & Pixel CNN Swap-In:** Verify `GRU` belief $m_t$, strategy registers $s_t$, and decoder-free `SimNorm` CNN encoder transfer cleanly.

---

## 4. Structured Iteration & Ablation Matrix

Change **one conceptual variable at a time** once Milestone 1 is live:

| Experiment | Comparison | Primary Metric | Decision Rule |
| :--- | :--- | :--- | :--- |
| **Graph Capacity** | `M=16 flat rank-0` vs. `M=64 top-k=4 micro-expert (r=8, d_s=16)` | 16-seed `id15`/`ood20` + `BipedalWalkerHardcore` return | Verify high-capacity graph matches/beats flat on `LunarLander` and dominates on `BipedalWalkerHardcore`. |
| **Consolidation** | $\lambda_{\text{cons}} \in \{0.0, 0.25, 1.0\}$ | Env steps to first `+100` 16-seed `id15` | Keep smallest $\lambda_{\text{cons}}$ that reliably locks in buffer breakthroughs without overfitting noise. |
| **Imagination Horizon** | $H \in \{4, 8, 12, 15\}$ with $H_{\text{train}} \in \{1, 4, 6\}$ | 16-seed IQM + open-loop `e_mse` & terminal `rew` MAE | Pick longest $H$ before compounding WM error degrades return. |
| **Surgical Masking** | Dense all-node `A_phi` edits vs. Sparse `K_edit = 2–4` + `K_ctx = 16` | `arch_only` 16-seed IQM, `r_improve`, untouched-node stability | Keep sparse patching if it eliminates `W`-style saturation and improves `M=64` scaling. |
| **Motor Substrate** | Direct actions vs. Hindsight Subgoals ($k \in \{1, 2, 4\}$) vs. Generational Ratchet | `BipedalWalkerHardcore` return + OOD `wind=20` stability | Adopt whichever substrate scales cleanest to `BipedalWalkerHardcore` with zero online drift. |

---

## 5. Standardized Evaluation Protocol

* **External Eval Suite:** **`16` fixed deterministic seeds** for ID (`wind=15`) and **`16` fixed deterministic seeds** for OOD (`wind=20`), strictly disjoint from training RNG.
* **Env-Step Milestones (Never Compare by Iteration Count Alone):** Report at **`25K, 50K, 75K, 100K, 150K, 200K, 300K`** real environment steps.
* **Headline Metrics:**
  1. **16-seed IQM (Interquartile Mean)** and **Mean $\pm$ SE**.
  2. **Success / Landing Rate** (`return >= +100` on `LunarLander`; `>= +200` on `BipedalWalkerHardcore`).
  3. **Last-3-Milestone Average** (stability) and **Active / Total Node Utilization**.
* **Multi-Seed Bar:** Confirm any milestone-passing seed-0 run across **3 training seeds (`0, 1, 2`)** before locking.
* **Baselines:** `PPO 300K/500K`, archived `v11_2_adam80` (`+140.92` OOD), `v2.2` (`0180d7c`), and 16-seed Contrast Probe anchor.

---

## 6. Additions for `docs/AGENTS.md` (Copy-Pasteable Governance Block)

Add the following section verbatim to `docs/AGENTS.md` so every implementing agent stays aligned with the long-term vision, scaling goals, and engineering rules:

```markdown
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
```