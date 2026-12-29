# Reference Map & Core Design Invariants (Frozen v1 Baseline)

This reference map traces every subsystem in the Unified Architecture back to its underlying literature principle, protects the five load-bearing efficiency/scalability invariants, and specifies the diagnostic fallback playbook if a vanilla v1 gate stalls.

## 1. World-Motor Substrate ($W_\theta$) & Representation Geometry
- **DreamerV3** (Hafner et al., 2025; arXiv:2301.04104): Deterministic recurrent core $h_t$ + discrete categorical stochastic latent $w_t$ with straight-through gradients; 1% unimix, 0.8/0.2 KL balancing, free bits (`1.0` nat), stationary `symlog` input scaling.
- **TD-MPC2** (Hansen et al., ICLR 2024; arXiv:2310.16828): **Stay decoder-free** — predict latent dynamics, reward, and continuation directly in latent space rather than reconstructing raw observations or pixels.
- **VICReg** (Bardes, Ponce, & LeCun, ICLR 2022; arXiv:2105.04906): Per-dimension variance hinge + off-diagonal covariance decorrelation on unnormalized encoder embeddings $e_t$ (never place LayerNorm immediately before VICReg).
- **EP-IDM** (Toso et al., Oct 2026; arXiv:2610.07540): Reconstructing the intervening $k$-step action sequence from endpoint latents $(z_t, z_{t+k})$ forces the encoder to retain unstable, controllable state directions without pixel reconstruction.
- **LeJEPA World Models** (NeurIPS 2026): Alignment + isotropic regularization recovers latents only up to orthogonal rotation ($h(z) = Qz$); pair VICReg with `l_coord` anchored to `wm_ema` (`z`, `mu_u`, `cat_kl(q_ema, q)`) + light elite behavioral anchoring to prevent rotational drift from breaking stored `StrategyGraph` keys $K_j$.

## 2. Skill Codec ($I_\theta, \Pi_\theta$) & Motor Conditioning
- **OPAL** (Ajay et al., ICLR 2021) & **SPiRL** (Pertsch et al., CoRL 2020): Continuous latent space of temporally extended closed-loop primitives $\Pi_\theta(a_t \mid z_t, u)$.
- **LAPO** (Schmidt & Jiang, ICLR 2024; arXiv:2312.10812): Information bottleneck on $I_\theta$ (`beta_u` KL + bounded `4 * tanh(mu_u / 4)` codomain) guarding against $z_t$-bypass shortcuts.
- **FiLM** (Perez et al., AAAI 2018; arXiv:1709.07871): Feature-wise affine modulation $(\gamma(u), \beta(u))$ inside $\Pi_\theta$.

## 3. Distributional Strategy Critic ($Q_\psi$), Normalization, & Blame Decomposition
- **TQC** (Kuznetsov et al., ICML 2020): Pool quantiles across ensemble heads and truncate top atoms in the Bellman target.
- **PopArt** (Hessel et al., AAAI 2019; van Hasselt et al., 2016): Rescale online and target output layers $(W, b)$ in lockstep whenever target scale updates.
- **Randomized Prior Functions** (Osband et al., NeurIPS 2018): Frozen random prior head + per-head Bernoulli bootstrap masks for OOD epistemic spread $\sigma_{\text{epi}}$.
- **IQL** (Kostrikov et al., ICLR 2022; arXiv:2110.06169): Expectile $V_{\text{ref}}(z)$ vs. MSE $Q_{\text{ref}}(z, a)$ separating action variation from stochastic transition variation — exact foundation of telescoping blame $(\Delta_{\text{pol}}, \Delta_{\text{env}})$.
- **AWR** (Peng et al., 2019; arXiv:1910.00177): Positive bounded advantage weights $\exp(\hat{A} / \beta)$ for `L_beh`.

## 4. Strategy Architect ($A_\phi$), Graph Encoding, & Evaluation Loop
- **Graphormer** (Ying et al., NeurIPS 2021): Additive edge attention biases + virtual `[CLS]` token.
- **Perceiver IO** (Jaegle et al., ICLR 2022; arXiv:2107.14795): $O(N \cdot T)$ cross-attention compression (12 learned queries per rollout).
- **DiT / AdaLN-Zero** (Peebles & Xie, ICCV 2023; arXiv:2212.09748): Global stance/round conditioning via AdaLN + near-zero residual gates.
- **Hoeffding Races** (Maron & Moore, NeurIPS 1993): 2-stage adaptive CRN racing (2 screening seeds, full 8 seeds for contenders + 1 random calibration non-contender).

## 5. Five Load-Bearing Invariants to Protect
1. **Zero historical graph syncing** — lazily re-encode replay transitions through $W_{\bar{\theta}}$ and pair in off-policy TD only with active/recent policies.
2. **One `wm_ema` pass** for both JEPA targets and coordinate anchoring (`forced_w=w.detach()` under `torch.no_grad()`).
3. **Slot-count ($M_{\max}$) and horizon ($T$) decoupling** — permutation-equivariant graphs + $O(N \cdot T)$ Perceiver + factorized bilinear edge heads.
4. **Support-free dimensionless scaling** — cold-start PopArt $S_{\text{rew}}, S_{\text{ret}}$.
5. **Stratified behavioral diversity** in $W_\theta$'s buffer — never pure FIFO of incumbent elites.

## 6. Diagnostic Fallback Playbook (Only When Triggered by Telemetry)
- **ST-gradient blowup/vanishing over contacts** → REINFORCE with $\lambda$-returns (DreamerV3).
- **Open-loop $H=4$ imagination drift** → Multi-particle Energy Score (Gneiting & Raftery, 2007).
- **Early Phase 2 control plateau with healthy $\Pi_\theta$ controllability** → Rank-2 per-node local linear feedback $u_j(z_t) = u_j + V_j(Q_j^\top z_t)$.
- **Shifted-return value compression** → Full shift-and-scale $(\mu, \sigma)$ PopArt (Hessel et al., 2019).
- **Late-training $z_t$-bypass** → Higher $\beta_u$ or VQ bottleneck on $u$ (LAPO) + higher archive/exploration share.
- **Long-horizon POMDP cue loss** → Causal Stochastic Transformer (STORM), detached-target $V_{\text{ref}}$ head on $z_t$, or AAWR.
- **Latched multi-phase corridor misvaluation** → Cached-phase / episode-start $p_t$ rollouts + state-conditioned edge gates $E_{ij}(z_t)$.
