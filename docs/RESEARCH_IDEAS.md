# Research Survey & Future Directions for `strategy-critic`

This document consolidates the RL / Weight-Space Learning literature related to `strategy-critic` and lays out principled research directions—especially for incorporating **episode trajectory information** (including true trajectory stitching) and **variable-topology architecture search** without turning the algorithm into a bolted-on hybrid.

---

## 1. Related Literature & Positioning

### 1.1 Parameter-Conditioned Critics in RL
The core loop in `strategy-critic`—training a critic directly on actor network parameters $\theta$ and optimizing $\theta$ via critic gradients / critic-guided search—belongs to a focused lineage of RL research:

* **Parameter-Based Value Functions (PBVFs)** — Faccio, Kirsch, & Schmidhuber (*ICLR 2021*, [arXiv:2006.09226](https://arxiv.org/abs/2006.09226)): Introduces $V(\theta)$, $V(s, \theta)$ (PSVF), and $Q(s, a, \theta)$ (PAVF) trained via MC or TD, derives off-policy policy gradient theorems over parameter-conditioned critics, and shows zero-shot policy improvement via gradient ascent in $\theta$.
* **Policy Evaluation Networks (PVNs)** — Harb, Schaul, Precup, & Bacon (*2020*, [arXiv:2002.11833](https://arxiv.org/abs/2002.11833)): Evaluates many policies on a fixed set of states (bucketed undiscounted return / KL loss) and introduces **Network Fingerprinting** (policy actions on learned probing states) to scale past flattened weights.
* **General Policy Evaluation and Improvement by Learning to Identify Few But Crucial States** — Faccio, Ramesh, Herrmann, Harb, & Schmidhuber (*EWRL 2022*, [arXiv:2207.01566](https://arxiv.org/abs/2207.01566)): Combines PBVFs with differentiable probing-state fingerprinting, scaling to 2×256 MLPs and enabling architecture-invariant zero-shot policy transfer.
* **Policy-extended Value Function Approximator (PeVFA)** — Tang, Meng, Hao, et al. (*AAAI 2022*, [arXiv:2010.09536](https://arxiv.org/abs/2010.09536); *ICML 2023*): Conditions $V(s, \pi)$ on policy embeddings (including layer-wise raw weights, OPR) for cross-policy value generalization inside Generalized Policy Iteration (no direct $\nabla_\theta V$ update).
* **ERL-Re²** — Hao, Li, Tang, Zheng, Fu, & Meng (*ICLR 2023*, [arXiv:2210.17375](https://arxiv.org/abs/2210.17375)): Splits a shared nonlinear state encoder from compact individual linear policy heads evaluated by a PeVFA surrogate.
* **Surrogate-Assisted Evolutionary RL** — **PE-SAERL** (Tang et al., *2023*, [arXiv:2301.13374](https://arxiv.org/abs/2301.13374)) and **AE + Hyperbolic NN Surrogate ERL** (*2025*, [arXiv:2505.19423](https://arxiv.org/abs/2505.19423)): Compress policy weight vectors via autoencoders and use policy-level surrogates (specifically ranking/pre-selection rather than exact fitness regression) to cut simulator rollouts. Similarly **PoRank** (*IJCAI 2024*) frames policy selection as cross-policy ranking.
* **Policy-Dynamics Value Functions (PD-VF)** — Raileanu, Goldstein, Szlam, & Fergus (*ICML 2020*, [arXiv:2007.02879](https://arxiv.org/abs/2007.02879)): Conditions a critic on both policy and environment-dynamics embeddings for fast adaptation.
* **Weight-Space Policy Generators / Sequence Models** — **Goal-Conditioned Generators of Deep Policies** (Faccio et al., *AAAI 2023*, [arXiv:2207.01570](https://arxiv.org/abs/2207.01570)), **G.pt** (Peebles et al., *2022*, [arXiv:2209.12892](https://arxiv.org/abs/2209.12892)), **Make-An-Agent** (Liang et al., *NeurIPS 2024*, [arXiv:2407.10973](https://arxiv.org/abs/2407.10973)), **TIPL** (*Mar 2025*, [arXiv:2503.04074](https://arxiv.org/abs/2503.04074) — autoregressive GPT over Temporal-SVD compressed PPO policy weight trajectories), and **Weight-Space In-Context RL** (*Dec 2026*, [arXiv:2612.24990](https://arxiv.org/abs/2612.24990)).

### 1.2 Graph Transformers & Transformers Directly on Network Weights
Flattened-weight MLPs struggle with hidden-neuron permutation symmetries and scaling symmetries. The **Weight Space Learning (WSL)** literature ([Maron et al., Mar 2026 survey](https://arxiv.org/abs/2603.10090)) has converged on graph- and transformer-based metanetworks:

* **Neural Graphs & Relational Transformer (`NG-T`)** — Kofinas et al. (*ICLR 2024 Oral*, [arXiv:2403.12143](https://arxiv.org/abs/2403.12143)): Closest architectural match to `StrategyCriticModel` — neurons as nodes (biases as features), weights/kernels as directed forward+backward edges, unique positional IDs only on input/output neurons, per-layer edge updates, plus optional **probe features**.
* **Graph Metanetworks (GMNs) with GRIT** — Lim, Maron, Law, Lorraine, & Lucas (*ICLR 2024 Spotlight*, [arXiv:2312.04501](https://arxiv.org/abs/2312.04501)): Parameter graphs for diverse architectures (MLPs, CNNs, ResNets, norms, Transformers) processed by MPNNs or the GRIT Graph Transformer.
* **Scale Equivariant Graph Metanetworks (`ScaleGMNs`)** — Kalogeropoulos, Bouritsas, & Panagakis (*NeurIPS 2024 Oral*, [arXiv:2406.10685](https://arxiv.org/abs/2406.10685)): Adds **scaling equivariance** (ReLU/tanh/sine rescaling symmetries) to graph metanetworks.
* **Hierarchical Graph Metanetworks (`H-GMNs`)** — Kalogeropoulos, Bouritsas, & Panagakis (*Nov 2026*, [arXiv:2611.34726](https://arxiv.org/abs/2611.34726)): Architecture-aware hierarchical pooling (neurons → layers → blocks) for improved sample efficiency and scalability.
* **Dynamic Neural Graph Encoder (`DNG-Encoder`)** (*TMLR 2026*, [arXiv:2607.02166](https://arxiv.org/abs/2607.02166)): Sequential layer-by-layer message passing to better approximate deep forward computation flow.
* **Non-Graph Weight Transformers** — **Neural Functional Transformers (`NFTs`)** (Zhou et al., *NeurIPS 2023*, [arXiv:2305.13546](https://arxiv.org/abs/2305.13546)), **SANE** (Schürholt, Mahoney, & Borth, *ICML 2024*, [arXiv:2406.09997](https://arxiv.org/abs/2406.09997)), and **Theta** (Knyazev et al., *Dec 2026*, [arXiv:2612.25075](https://arxiv.org/abs/2612.25075)).

**What is distinct in `strategy-critic` (`upgrade/graph-transformer-critic`):**
1. Applying a permutation-invariant Graph Transformer (including `seq_gt`, `hier_gt`, and `bipartite_gt` variants) as an **online RL return critic** with RankNet + Huber loss and epistemic ensemble LCB/UCB driving critic ascent, Guided ES, and MAP-Elites.
2. **Inline bidirectional signed message passing** ($W h_{\text{src}}$ and $W^\top h_{\text{dst}}$ with orthogonal 2D geometric spatial bases for `Conv2d`/`PoolLinear` kernels) fused directly inside the Graph Transformer attention blocks.

**Notable weight-space inductive bias still worth exploring:** adding **`ScaleGMN`-style scaling equivariance** for positive ReLU neuron rescaling (or sign symmetry for `tanh`) so functionally identical rescaled policies map to identical critic predictions.

---

## 2. Principled Ways to Incorporate Episode Trajectories

### 2.1 The Bottleneck & Two Non-Negotiable Design Constraints
Currently, a 1,000-step episode trajectory $\tau = (s_0, a_0, r_0, \dots, s_T)$ is collapsed into a single scalar return $R(\theta)$ in `PolicyReplayBuffer`, throwing away dense temporal, behavioral, and dynamical information.

Any trajectory integration must respect two principles:
1. **Single unified algorithm:** Keep the Strategy Critic over $\theta$ as the core optimization engine—avoid bolting on a disconnected PPO/TD3 learner.
2. **Target stationarity:** `WorldModel` was intentionally disabled as an upstream policy encoder in `train.py` because shifting the encoder makes $\theta \mapsto R(\theta)$ non-stationary and invalidates `PolicyReplayBuffer`. All trajectory mechanisms below preserve stationary buffer targets.

---

### 2.2 Idea 1 — Trajectory-Derived Auxiliary Targets on `encode_policy(theta)` *(Lowest Risk, Zero Change to Actor Update)*

Relieve the 1-scalar supervision bottleneck on `readout = encode_policy(theta)` by predicting compact, stationary trajectory summaries alongside return:
* **Multi-horizon / Multi-$\gamma$ return profile:** Predict returns at multiple discount factors (e.g., $\gamma \in \{0.9, 0.99, 0.999, 1.0\}$) or segmented episode returns (early / mid / late) + episode length. Distinguishes *"fast start then fall"* from *"survive passively"* and provides lower-variance signal early in training.
* **Trajectory outcome / state-distribution summaries:** Auxiliary heads predicting mean/std of visited observations, terminal state, or action-magnitude stats.
* **Behavioral metric alignment on `z_hat(theta)`:** Supervise the unit-hypersphere embedding `z_hat` (already used for diversity in `policy_diversity.py`) with a contrastive/metric loss so $\cos(\hat{z}(\theta_1), \hat{z}(\theta_2))$ tracks actual functional similarity (action agreement on visited trajectory states or state-visitation distance). This encourages the critic to collapse non-permutation functional symmetries (ReLU rescaling, dead units).

---

### 2.3 Idea 2 — Differentiable Trajectory "Probe Activations" on Graph Nodes *(Pure Neural-Graph Upgrade)*

Currently `NodeEncoder` only feeds scalar biases $b_i$ into hidden neurons, leaving the Graph Transformer blind to which hidden neurons are dead (ReLU $\le 0$), saturated ($\tanh \approx \pm 1$), or active on the actual manifold of visited states.

* Maintain a fixed (or slowly refreshed) anchor set of real trajectory states $\{s_1, \dots, s_M\}$ (ideally high-leverage states where elite and mediocre policies diverge).
* Inside the critic forward pass, run a fast **differentiable** forward pass of $\theta$ on $\{s_1, \dots, s_M\}$ and attach each neuron's activation vector (or moments) as node features on that neuron in the policy graph (mirroring **probe features** in `NG-T`, Kofinas et al., ICLR 2024).
* **Properties:**
  * Strictly **permutation-equivariant** (permuting neuron $i$ permutes its activation vector identically).
  * Exposes **scaling and dead-neuron symmetries** directly on the real state manifold.
  * **Fully differentiable in $\theta$**: $\nabla_\theta V_\psi(\theta)$ carries both structural weight gradients and functional activation gradients.
  * **Stationary**: probe activations are recomputed dynamically from `flat_params`, so old buffer entries remain valid.

---

### 2.4 Idea 3 — State-Conditioned Critic $V_\psi(s, \theta)$ vs. True Trajectory Stitching

Extending the critic to $V_\psi(s, \theta) = \text{head}(\text{encode\_policy}(\theta), s)$ trained on returns-to-go $G_t$ multiplies supervision by $50\text{--}1000\times$ per episode and lets policy optimization maximize $\mathbb{E}_{s \sim \mathcal{D}}[V_\psi(s, \theta)]$ across all visited/recovery states (not just $s_0$) with minimal extra Graph Transformer FLOPs (encode $\theta$ once, evaluate the lightweight state head across $K$ states).

**However, on-policy $V_\psi(s, \theta)$ alone cannot perform true trajectory stitching**—reasoning *"if $\theta$ executes early plan A to reach intermediate state $s^*$, and also executes late plan B from $s^*$, it will achieve higher total reward."* To capture the causal transition link $(s, a) \to s'$ in a principled, single-objective way, there are two exact generalizations:

#### Path A (Model-Free): Parameter-Based Action-Value Function $Q_\psi(s, a, \theta)$
* **Architecture:** Run the Graph Transformer **once** on $\theta$ to get $z = \text{encode\_policy}(\theta)$, then pass $(z, s, a)$ to a lightweight ensemble readout head $Q_\psi(z, s, a)$.
* **Off-policy Bellman stitching:** For *any* real transition $(s_t, a_t, r_t, s_{t+1}, d_t)$ from any historical policy in the transition buffer and *any* policy $\theta$ (including newly proposed $\theta$ never rolled out):
  $$y = r_t + \gamma (1 - d_t)\, Q_{\bar\psi}\!\big(s_{t+1},\; \pi_\theta(s_{t+1}),\; \theta\big)$$
  *(For discrete actions, use the exact expectation $\sum_{a'} \pi_\theta(a' \mid s_{t+1}) Q_{\bar\psi}(s_{t+1}, a', \theta)$.)*
  If policy $\theta_A$ reaches a good state $s^*$ and fails, while $\theta_B$ succeeds from $s^*$, then for a candidate $\theta_{AB}$ matching $\theta_A$ early and $\theta_B$ late, $Q_{\bar\psi}(s^*, \pi_{\theta_{AB}}(s^*), \theta_{AB})$ backs up along $\theta_A$'s trajectory all the way to $s_0$—stitching the two behaviors with zero new rollouts.
* **Unified 2-term policy gradient:** Optimize a single objective $J(\theta) = \mathbb{E}_{s \sim \mathcal{D}}[Q_{\text{LCB}}(s, \pi_\theta(s), \theta)]$:
  $$\nabla_\theta Q_\psi(s, \pi_\theta(s), \theta) = \underbrace{\nabla_a Q_\psi(s, a, \theta)\big|_{a=\pi_\theta(s)} \nabla_\theta \pi_\theta(s)}_{\text{Local action credit assignment at } s} \;+\; \underbrace{\nabla_\theta Q_\psi(s, a, \theta)\big|_{a=\pi_\theta(s)}}_{\text{Global weight-space foresight via Graph Transformer}}$$
  This mathematically unifies DDPG/TD3 (Term 1 only) and `strategy-critic` (Term 2 only) in one critic and one objective.
* **Stabilization:** Blend exact on-policy MC / $n$-step returns-to-go for the transition's own generating policy (zero bootstrap bias) with off-policy Bellman backups for current/nearby candidate policies, and keep `StrategyCriticEnsemble`'s LCB (`mean - beta * std`) to guard against OOD $(a, \theta)$ overestimation.
* **Universality advantage:** Works seamlessly across continuous control, discrete actions (exact expectation, no Gumbel-Softmax), and pixel environments (`CarRacing-v3`, no pixel reconstruction world model needed).

#### Path B (Model-Based): Differentiable World Model $M_\phi(s, a) + V_\psi(s, \theta)$
* **Architecture:** Train an ensemble differentiable World Model $M_\phi(s, a) \to (\hat{s}', \hat{r}, \hat{d})$ on real trajectories, kept **strictly outside the actor** so $\theta \mapsto V(s, \theta)$ stays stationary.
* **Explicit short-horizon lookahead + live Strategy Critic bootstrap:** Starting from real buffer states $s_0$ (or $s_t$), unroll $\theta$ for a short horizon $H \in [3, 15]$ steps inside $M_\phi$ and bootstrap at step $H$ with $V_\psi(\hat{s}_H, \theta)$:
  $$J_H(\theta) = \mathbb{E}_{s_0 \sim \mathcal{D}}\!\left[\sum_{k=0}^{H-1} \gamma^k \hat{r}_k + \gamma^H V_\psi(\hat{s}_H, \theta)\right], \qquad \hat{a}_k = \pi_\theta(\hat{s}_k),\; (\hat{s}_{k+1}, \hat{r}_k) = M_\phi(\hat{s}_k, \hat{a}_k)$$
  Differentiating $J_H(\theta)$ w.r.t. $\theta$ simultaneously:
  1. Backpropagates through $M_\phi$ to adjust early actions so $\theta$ steers into high-value states $\hat{s}_H$.
  2. Backpropagates directly into the $\theta$ input of $V_\psi(\hat{s}_H, \theta)$ so $\theta$ also improves its post-$\hat{s}_H$ strategy.
  Unlike Dreamer/MBPO (whose terminal critic is frozen to one old policy), $V_\psi(\hat{s}_H, \theta)$ updates **live** as $\theta$ changes.
* **Additional uses of $M_\phi$:** Off-policy $H$-step Bellman backups for training $V_\psi(s, \theta)$ on arbitrary $\theta$, plus fast GPU Dyna-style pre-screening of critic-optimized candidates before spending real rollouts.
* **Tradeoffs:** Strongest multi-step credit assignment on low-dim continuous physics, but introduces world-model bias on stiff contacts (`Hopper-v5`) and needs extra machinery for discrete actions (Gumbel-Softmax) or pixels (latent world model like TD-MPC2 / Dreamer).

### 2.5 Trajectory Integration Summary & Recommended Progression

| Mechanism | Trajectory Signal | Stitching? | Universal (Cont / Disc / Pixels)? | Risk / Complexity |
| :--- | :--- | :--- | :--- | :--- |
| **1. Auxiliary heads + `z_hat` metric loss** | Multi-$\gamma$ returns, ep len, visited stats | No | Yes | Very low |
| **2. Differentiable probe activations on nodes** | Real visited trajectory states | Implicitly via behavior | Yes | Low–Medium |
| **3. On-policy $V_\psi(s, \theta)$** | All $(s_t, G_t)$ | No (multi-state only) | Yes | Medium |
| **4. Path A: $Q_\psi(s, a, \theta)$ (PAVF)** | All $(s_t, a_t, r_t, s_{t+1})$ off-policy TD + MC | **Yes (model-free)** | **Yes (seamless)** | Medium |
| **5. Path B: World Model + $V_\psi(s, \theta)$** | Full dynamics + $H$-step rollouts | **Yes (explicit lookahead)** | Best on low-dim continuous | High (model bias + 2nd model) |

**Recommended order of experiments:**
1. **Multi-horizon auxiliary heads + behavioral metric loss on `z_hat`** (quickest validation of denser trajectory supervision).
2. **Differentiable trajectory probe activations on hidden nodes** (makes the Graph Transformer aware of dead/saturated neurons on real states).
3. **Path A: $Q_\psi(s, a, \theta)$** with blended on-policy MC + off-policy Bellman targets and ensemble LCB (cleanest universal path to true trajectory stitching).
4. **Path B: Short-horizon World Model + $V_\psi(s, \theta)$** if explicit multi-step planning is still needed on hard sparse-reward / long-horizon continuous physics tasks.

---

## 3. Generating & Updating Network Architecture (Topology + Weights)

### 3.1 Literature Landscape
Research that modifies the neural graph structure itself splits into three tracks:
* **Joint topology + weight optimization:**
  * **SWAT-NN** (Huang, Montazerin, & Srivastava, *Jun 2025*, [arXiv:2506.08270](https://arxiv.org/abs/2506.08270)): Multi-scale autoencoder embedding both architecture and weights into a continuous latent space for joint gradient-based optimization (currently synthetic regression only).
  * **NEAT** (Stanley & Miikkulainen, *2002*): Classic neuroevolution mutating nodes, skip edges, and weights jointly via episodic RL fitness.
  * **GNAP** (*Mar 2026*, [arXiv:2603.19759](https://arxiv.org/abs/2603.19759)), **RigL** (*ICML 2020*), **GradMax** (*ICLR 2022*): Online growing, pruning, and sparse rewiring during training.
* **Graph metanetworks editing structure (pruning / cross-architecture):**
  * **Meta Pruning via GMNs** (Liu et al., *May 2025*, [arXiv:2506.12041](https://arxiv.org/abs/2506.12041)), **Metanetworks as Regulatory Operators** (*ICLR 2026*) / **H-GMNs** (*Nov 2026*, [arXiv:2611.34726](https://arxiv.org/abs/2611.34726)), and **CrossGMN** (*Oct 2026* — cross-architecture weight transfer from a source graph to a smaller target graph).
* **Architecture-only DAG generation (NAS):**
  * **D-VAE** (Zhang et al., *2019*, [arXiv:1904.11088](https://arxiv.org/abs/1904.11088)), **Multi-conditioned Graph Diffusion for NAS** (Asthana et al., *TMLR 2024*, [arXiv:2403.06020](https://arxiv.org/abs/2403.06020)), **DGPO** (Liuliakov, Hermes, & Hammer, *IJCNN 2026*, [arXiv:2602.19261](https://arxiv.org/abs/2602.19261) — RL-steered discrete DAG diffusion), **DIFFNAS** (Sun et al., *Oct 2026*, [arXiv:2610.41818](https://arxiv.org/abs/2610.41818) — predictor-free discrete graph diffusion + DDPO with zero-cost proxies), and **WANNs** (Gaier & Ha, *NeurIPS 2019* — topology-only RL control).

### 3.2 Future Opportunity for `strategy-critic`
Almost no existing system uses a **weight-space Graph Transformer critic to evaluate and co-optimize variable-topology RL policies** (both structure and weights):
* Right now, `StrategyCriticModel` indexes several projections by fixed `seq_layer_offsets` / `param_slices` (fixed layer count and widths).
* Replacing per-layer indexed projections with **node/edge-type shared projections** (as in `NG-T` / `GMN`) would allow a single Graph Transformer critic to score **heterogeneous actor topologies** directly.
* That unlocks **critic-guided NEAT / structural mutation** (add/split neuron, insert skip connection, prune dead edge) where structural proposals are ranked and weight-refined through the critic before spending environment rollouts—combining NEAT's topology search with `strategy-critic`'s sample efficiency.
