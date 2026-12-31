# Strategy-Critic: Phase 1 Architecture Plan

## 1. Executive Summary & Design Philosophy

This document specifies **Phase 1** of a modular, hierarchical reinforcement learning architecture built on top of an anchored latent world model (`MoP-JEPA`). The core thesis is that a **Strategy Architect** (a conditional hypernetwork) can synthesize neural control strategies directly in weight space, guided by a **Graph Transformer Strategy Critic** and executed by a **self-aware, closed-loop Skill Layer**.

### Grounding in Original v1
Phase 1 is grounded strictly in what was empirically validated in **original v1**—specifically, the plain raw-weight Graph Transformer Critic and its update pacing—while deliberately **excluding** unvalidated stabilization plumbing from `v2–v4` refactors:
* **Included from v1:** Plain scalar Graph Transformer Critic operating on raw MLP weights, empirical Critic update pacing ($N_Q$), and a grounded motor/skill substrate.
* **Excluded from `v2–v4`:** `PopArt` / `PopArt-TQC` normalization, `symlog` observation scaling, `v2–v4` epistemic-collapse and episode-boundary patches, 20% off-policy candidate caps, and dual `wm_ema` / `wm_slow_ema` anchoring machinery.

---

## 2. Phase 1 Architecture Scope

### Base Infrastructure: `MoP-JEPA` Latent Space
* **Representation:** Anchored latent belief state $z_t \in \mathbb{R}^{d_z}$ carrying observation history.
* **Phase 1 Stability:** To isolate Nodes 1–4 from latent coordinate drift during initial verification, `MoP-JEPA` is either **frozen after initial seed warmup** or updated at a minimal slow rate alongside the replay buffer.

---

### Node 1: Closed-Loop Skill Layer ($\pi_\theta$) & Feasibility Ensemble ($\hat{d}_e$)

The Skill Layer executes $k$-step macro-transitions $z_t \to z'$ commanded by a Strategy, while separately tracking its own motor competence.

#### 1.1 Skill Controller ($\pi_\theta$)
* **Inexact-$\Delta z$ Input Conditioning (`DCP` / `FuN` style):**
  Rather than feeding raw residual vectors $z' - z_t$ (which can produce extreme activations when a Strategy emits an oversized or slightly off-manifold target), $\pi_\theta$ decomposes the target residual into a **unit direction** and a **clamped radius**:
  $$\pi_\theta\!\left(a_t \;\middle|\; z_t,\; \frac{z' - z_t}{\|z' - z_t\|_2 + \epsilon},\; \min\!\left(\|z' - z_t\|_2,\, r_{\max}\right)\right)$$
* **On-the-Fly Capped Geometric Hindsight (`WGCSL`-style):**
  Raw trajectories of length $T$ are stored without materializing pairs ($O(1)$ storage overhead). During minibatch sampling, for each anchor $(z_t, a_t)$, sample a future offset $\Delta \in \{1, 2, \dots, k_{\max}\}$ with $k_{\max} \approx 1.5k\text{–}2k$ (wider than the macro execution horizon $k$ to provide a smooth homing margin), weighted by $\gamma^\Delta$. Apply small distance-scaled Gaussian jitter $\tilde{z}^+ = z_{t+\Delta} + \epsilon_{\text{jitter}}$ so $\pi_\theta$ generalizes smoothly across nearby off-manifold targets.
* **Default-On BCE Contrastive Action Lift (Stochasticity / Luck Filter):**
  To decouple genuine causal control from stochastic luck (e.g., favorable wind gusts or lucky bounces), pair each hindsight sample $(z_i, a_i, z_i^+)$ with $K$ negative future states $\{z_j^-\}$ drawn strictly from **other trajectories** in the minibatch (never from $[t+1, t+k_{\max}]$ of the same rollout, ensuring multi-step progress is never penalized as a negative).
  Train two lightweight supervised binary classifiers with Binary Cross-Entropy (BCE) using a smooth metric head ($-\|\phi(x) - \psi(z')\|_2 + b$):
  1. Action-conditioned scorer $f_\psi(z, a, z')$
  2. Action-free baseline $f_0(z, z')$ using the exact same negative distribution $q(z')$.

  Subtracting the logits cancels $q(z')$ and $\log K$ identically, yielding the causal action lift:
  $$A(z_t, a_t, z_{t+\Delta}) = f_\psi(z_t, a_t, z_{t+\Delta}) - f_0(z_t, z_{t+\Delta}) = \log \frac{p(z^+ = z_{t+\Delta} \mid z_t, a_t)}{p(z^+ = z_{t+\Delta} \mid z_t)}$$
  The Skill Layer minimizes advantage-weighted hindsight behavioral cloning:
  $$\mathcal{L}_{\text{skill}}(\theta) = -\mathbb{E}\!\left[\, \gamma^\Delta \, \text{clip}\!\left(\exp\!\left(\frac{A(z_t, a_t, z_{t+\Delta})}{\tau}\right),\, 0,\, w_{\max}\right)\, \log \pi_\theta(a_t \mid z_t, \tilde{z}^+) \,\right]$$

#### 1.2 Arrival-Distance Feasibility Ensemble ($\hat{d}_e$)
* **Function:** Predicts expected latent $L_2$ arrival distance $\mu_{\text{skill}}(z_t, z')$ (competence) and epistemic uncertainty $\sigma_{\text{skill}}(z_t, z')$ (skill frontier).
* **Strict Data Boundary (No Label Leakage):** $\hat{d}_e$ trains **exclusively on real commanded skill attempts** $(z_t, z'_{\text{cmd}}, \|z_{t+k} - z'_{\text{cmd}}\|_2)$. Hindsight pairs are **never** fed to $\hat{d}_e$, as they have $0.0$ arrival error by construction and would blind the ensemble to unreachable commands.

---

### Node 2: Strategy Encoding ($S$)
* **Architecture:** Plain, stateless **2-layer MLP** mapping anchored belief $z_t$ to a squashed diagonal Gaussian $(\mu, \sigma)$ over bounded local target displacements $\|\Delta z_t\|_2 \le r_k$ (so $z' = z_t + \Delta z_t$).
* **Execution:** Replans every $k$ environment steps. No private recurrence; `MoP-JEPA`'s belief state $z_t$ carries observation history, keeping $S$ strictly Markovian in $z_t$ for exact off-policy evaluation.

---

### Node 3: Strategy Critic ($Q$)
* **Architecture:** Original v1's **plain scalar $k$-step Graph Transformer Critic** ensemble $Q(z_\tau, \Delta z_\tau, S)$ operating directly on the raw 2-layer MLP weights of $S$.
* **Training:** Standard off-policy $k$-step discounted reward TD backups. No auxiliary `TD-JEPA` successor-feature heads and no behavioral probe-state encoders.

---

### Node 4: Strategy Architect ($A_\phi$)
* **Architecture:** From-scratch conditional hypernetwork $A_\phi(\xi, d) \to \theta_S$, mapping a random latent seed $\xi \sim \mathcal{N}(0, I)$ and a discrete dial profile $d$ directly to bounded 2-layer MLP weights $\theta_S$.
* **Objective:** Trained directly via gradients through the frozen Graph Transformer Critic and Feasibility Ensemble:
  $$\mathcal{J}(\phi) = \mathbb{E}_{z \sim \mathcal{D},\, \xi,\, d}\!\Big[\, Q_{\text{mean}}(z, S(z), S) \;+\; \beta_d\,\text{clip}(\sigma_Q) \;+\; \lambda_{\text{skill}, d}\, U_{\text{skill}}(z, z + S(z)) \;+\; \lambda_{\text{div}, d}\,\mathcal{R}_{\text{div}}(\{S(z)\}) \,\Big]$$
  where $U_{\text{skill}}$ penalizes $\mu_{\text{skill}}$ for safe-feasible profiles and rewards $\sigma_{\text{skill}}$ for skill-frontier profiles, and $\mathcal{R}_{\text{div}}$ repels strategies in **$\Delta z(z)$ output space** (never raw weight space, preventing permutation cheating).
* **Anti-Hacking Guardrails:** Hard weight-norm bounds on generated $\theta_S$, clipped $\sigma_Q$, and strict throttling of Architect gradient steps per Critic refresh.
* **Phase 1 Fixed Dial Profiles:** Phase 1 runs a **fixed rollout split** across 5 coherent discrete profiles:
  1. `exploit`: Pure conservative value maximization ($\beta \le 0$).
  2. `safe-feasible`: Value maximization plus penalty on predicted Skill arrival error $\mu_{\text{skill}}$.
  3. `strategy-explore`: Positive $\beta$ rewarding Critic ensemble disagreement $\sigma_Q$.
  4. `skill-frontier`: Positive $\lambda_{\text{skill}}$ rewarding Skill ensemble uncertainty $\sigma_{\text{skill}}$ to expand motor repertoire.
  5. `novel-basin`: Positive $\lambda_{\text{div}}$ repelling $\Delta z(z)$ outputs from the current elite archive.

---

## 3. Learning-Step Cadence & Staged Warmup

Let $N_Q$ denote original v1's empirical Critic gradient steps per rollout cycle.

### Staged Warmup
1. **Stage 0 (Seed & Motor Warmup):** Collect initial rollouts using random bounded MLP strategies. Train `MoP-JEPA`, $\pi_\theta$, $(f_\psi, f_0)$, and $\hat{d}_e$ until Skill arrival error drops monotonically. (Optionally freeze `MoP-JEPA` here for pass-1 isolation.)
2. **Stage 1 (Critic Warmup):** Unfreeze Graph Transformer Critic TD updates while keeping $A_\phi$ frozen until Critic TD error stabilizes on real rollouts.
3. **Stage 2 (Full Loop):** Unfreeze Architect $A_\phi$ updates on the fixed 5-profile rollout split.

### Per-Cycle Update Ratios & Replay Windows
* **Skill Layer ($\pi_\theta, f_\psi, f_0$):** **Fastest ($2\times\text{–}4\times N_Q$)** — purely supervised with a large hindsight data multiplier; long replay buffer.
* **Feasibility Ensemble ($\hat{d}_e$) & Strategy Critic ($Q$):** **Baseline ($N_Q$)** — use a **shorter / recency-weighted replay window** so outdated crashes from an immature Skill Layer age out as $\pi_\theta$ improves.
* **Strategy Architect ($A_\phi$):** **Slowest ($1\text{–}5$ steps per Critic refresh, $\ll N_Q$)** — tightly interleaved with real rollouts so Critic-fooling weights are immediately evaluated and corrected.

---

## 4. Phase 1 Telemetry & Experimental Knobs

Every rolled-out strategy is tagged with its generating `dial_profile`. Phase 1 logs four attribution metrics per profile over rolling windows to quantify which dials drive real progress and enable future pruning:

| Metric | Definition | Diagnostic / Pruning Purpose |
| :--- | :--- | :--- |
| **Elite Breakthrough Rate** | Fraction of rollouts entering the elite archive (plus 90th-percentile return) | Measures direct upper-tail discovery lift without penalizing exploratory arms for low mean return |
| **Skill Frontier Yield** | Post-update drop in arrival error & $\sigma_{\text{skill}}$ on visited $(z_t \to z')$ pairs | Captures indirect value of `skill-frontier` rollouts that unlock maneuvers before `exploit` cashes in |
| **Critic Calibration Gap** | Predicted $Q$ vs. realized return (and mean TD error) | Immediately flags adversarial Critic hacking (predicted $Q$ rising while realized returns stall) |
| **Archive Behavioral Distance** | Mean $\Delta z(z)$ divergence from current elites on shared replay states | Verifies `novel-basin` diversifies behavior rather than collapsing or permuting weights |

### Primary Phase 1 Sweep Knobs
1. **Architect steps per Critic refresh** (watch `Critic Calibration Gap`).
2. **Critic / $\hat{d}_e$ replay recency window** (watch TD variance and stale feasibility estimates).
3. **Action Lift temperature $\tau$ and weight clip $w_{\max}$** (watch logged $A(z, a, z^+)$ distribution).
4. **Macro horizon $k$ vs. hindsight cap $k_{\max}$** (keep $k_{\max} \approx 1.5k\text{–}2k$).

---

## 5. Relevant Research Context

* **Hindsight & Horizon Weighting (`HER`, `HAC`, `GCSL` / `WGCSL`):** `HER` (Andrychowicz et al., 2017) and `HAC` (Levy et al., 2019) established multi-step hindsight relabeling for hierarchical skill layers. `WGCSL` (Yang et al., 2022) demonstrated that $\gamma^\Delta$ geometric horizon weighting plus advantage weighting prevents supervised hindsight from cloning wandering detours.
* **Stochasticity & Contrastive Action Lift (`Contrastive RL`, `ESPER`, `GoFAR`, `RCRL`):** `ESPER` (Paster et al., 2022) proved plain hindsight BC fails under environment stochasticity due to luck bias. `Contrastive RL` (Eysenbach et al., 2022) framed multi-step goal reaching as binary classification over geometric future occupancy; our BCE Action Lift ($f_\psi - f_0$) adapts this density-ratio formulation to weight `WGCSL` without TD bootstrapping. `RCRL` (2026) highlights targeted branching negatives when random batch negatives become too easy.
* **Handling Inexact / Off-Manifold Subgoals (`FuN`, `DCP`, `HIRO`):** `FuN` and `DCP` (2026) motivate decomposing target residuals into unit direction plus bounded radius so low-level controllers stay smooth under slightly off-manifold or oversized high-level commands.
* **Strategy Expressivity & Scaling (`SimBa` / `SimbaV2`, `SAC Flow`):** `SimbaV2` (2025) introduces hyperspherical residual MLPs for stable deep RL scaling; `SAC Flow` (2026) enables multimodal continuous action distributions via flow matching.
* **Dynamic Exploration Scheduling (`Agent57`):** Motivates using a non-stationary sliding-window / discounted-UCB bandit over discrete exploration profiles once attribution signals are validated.

---

## 6. Future Work (Trigger-Gated)

The following extensions are intentionally deferred out of Phase 1 and should only be activated when Phase 1 telemetry confirms the corresponding bottleneck:

* **Dynamic Dial Scheduling (Sliding-Window Bandit):** Replace the fixed exploratory profile split with a discounted-UCB or sliding-window bandit—keeping a fixed `exploit` anchor quota and a minimum $\epsilon_{\min}$ exploration floor—once Phase 1 logs confirm distinct, phase-dependent breakthrough and skill-yield signatures across profiles.
* **Hard Local-Branching Negatives (`RCRL`-style):** If logged Action Lift $A(z, a, z^+)$ collapses near zero because cross-trajectory batch negatives are trivially separated by coarse proximity.
* **Off-Policy `HER` + Skill Critic (SAC/TD3):** If high-noise stochastic physics still causes `WGCSL` + Action Lift to clone suboptimal arcs.
* **Learned Temporal Distance (`TEMPO` head):** If plain latent $L_2$ arrival distance stalls around obstacles or curved non-Euclidean dynamics.
* **Higher-Expressivity Strategies (`SimbaV2`, Flow-Matching, Transformer, GRU):** Once the 2-layer MLP pipeline is verified and hits a clear capacity, multimodality, or internal commitment-memory ceiling.
* **Distributional Quantile Critic ($\alpha$ Aleatoric Risk Dial) & Multi-$\gamma$ Horizon Dial:** For high-variance stochastic tasks where crash avoidance directly conflicts with upside exploration.
* **Parent-Editing Architect $A_\phi(S_{\text{parent}}, \xi, d)$:** If from-scratch weight synthesis struggles to refine elites as strategy network size scales up.