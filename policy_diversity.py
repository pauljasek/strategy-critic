"""Principled, non-exploding policy diversity and multi-basin exploration primitives.

Avoids both naive Euclidean weight repulsion (which explodes norms and is fooled by hidden-unit
permutation symmetries) and domain-specific control hacks by combining:
  1. Functional action-space diversity (k-center farthest-point selection on reference states)
     over bounded-norm policies — guarantees warmup spans the full action space automatically.
  2. Unit-hypersphere repulsion in the Graph Transformer's strictly permutation-invariant
     policy embedding space z_hat(theta) — cannot explode and cannot be cheated by permutations.
  3. Compact behavioral + embedding archive for Quality-Diversity (QD) multi-basin exploration.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_action_signatures(
    flat_params: torch.Tensor,
    ref_obs: torch.Tensor,
    policy_cls,
    policy_kwargs: dict,
    action_type: str = "continuous",
    obs_mean: np.ndarray | None = None,
    obs_std: np.ndarray | None = None,
) -> torch.Tensor:
    """Evaluate policies on a fixed batch of reference states -> bounded signature [N, M * action_dim].

    For continuous actions, signatures are tanh(raw) in [-1, 1].
    For discrete actions, signatures are softmax(raw) in [0, 1].
    Works uniformly for both PolicyModel (vector obs) and CNNPolicyModel (image obs).
    """
    if flat_params.ndim == 1:
        flat_params = flat_params.unsqueeze(0)
    n = flat_params.shape[0]
    if n == 0 or ref_obs.shape[0] == 0:
        return torch.zeros(n, 1, dtype=torch.float32)

    obs_in = ref_obs.detach().cpu().float()
    if obs_mean is not None and obs_std is not None and obs_in.ndim == 2:
        om = torch.as_tensor(obs_mean, dtype=torch.float32).reshape(1, -1)
        os_ = torch.as_tensor(obs_std, dtype=torch.float32).reshape(1, -1).clamp(min=1e-2)
        obs_in = torch.clamp((obs_in - om) / os_, -5.0, 5.0)

    model = policy_cls(**policy_kwargs, orthogonal_init=False)
    model.eval()
    sigs = []
    for i in range(n):
        model.load_flat_parameters(flat_params[i].detach().cpu())
        raw = model(obs_in)
        if action_type == "continuous":
            act = torch.tanh(raw)
        else:
            act = torch.softmax(raw, dim=-1)
        sigs.append(act.reshape(-1))
    return torch.stack(sigs, dim=0)


@torch.no_grad()
def select_diverse_policies_functional(
    pool_params: torch.Tensor,
    num_select: int,
    ref_obs: torch.Tensor,
    policy_cls,
    policy_kwargs: dict,
    action_type: str = "continuous",
    obs_mean: np.ndarray | None = None,
    obs_std: np.ndarray | None = None,
    seed_indices: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy Farthest-Point (k-center) selection maximizing functional action-space coverage.

    Returns (selected_params [num_select, P], selected_signatures [num_select, D_sig]).
    """
    n_pool = pool_params.shape[0]
    k = min(int(num_select), n_pool)
    sigs = compute_action_signatures(
        flat_params=pool_params,
        ref_obs=ref_obs,
        policy_cls=policy_cls,
        policy_kwargs=policy_kwargs,
        action_type=action_type,
        obs_mean=obs_mean,
        obs_std=obs_std,
    )
    if k >= n_pool:
        return pool_params.clone(), sigs

    # Normalize distances by sqrt(dim) so dispersion scale is invariant to action_dim and |S_ref|.
    scale = max(float(sigs.shape[1]) ** 0.5, 1.0)
    dist_mat = torch.cdist(sigs, sigs, p=2) / scale

    chosen: list[int] = []
    if seed_indices:
        for idx in seed_indices:
            if 0 <= idx < n_pool and idx not in chosen and len(chosen) < k:
                chosen.append(idx)
    if not chosen:
        # Start from the candidate closest to the median signature, then span outward to all extremes.
        med = sigs.mean(dim=0, keepdim=True)
        d_med = torch.cdist(sigs, med, p=2).squeeze(-1)
        chosen.append(int(torch.argmin(d_med).item()))

    min_dists = dist_mat[chosen[0]].clone()
    for idx in chosen[1:]:
        min_dists = torch.minimum(min_dists, dist_mat[idx])
    for idx in chosen:
        min_dists[idx] = -1.0

    while len(chosen) < k:
        nxt = int(torch.argmax(min_dists).item())
        chosen.append(nxt)
        min_dists = torch.minimum(min_dists, dist_mat[nxt])
        min_dists[nxt] = -1.0

    sel_idx = torch.tensor(chosen, dtype=torch.long)
    return pool_params[sel_idx].clone(), sigs[sel_idx].clone()


def hypersphere_repulsion_loss(
    z_hat: torch.Tensor,
    archive_z: torch.Tensor | None = None,
    temperature: float = 0.25,
) -> torch.Tensor:
    """Bounded, permutation-invariant pairwise + archive repulsion on the unit hypersphere S^{D-1}.

    Minimizing this loss pushes policy embeddings z_hat apart on the unit sphere via smooth
    temperature-scaled cosine repulsion (uniformity / Stein-like kernel). Because ||z_hat|| = 1,
    this objective is strictly bounded and cannot cause weight explosion.
    """
    n = z_hat.shape[0]
    if n == 0:
        return z_hat.new_tensor(0.0)

    tau = max(float(temperature), 1e-3)
    losses = []

    if n > 1:
        sim_self = (z_hat @ z_hat.T) / tau
        eye = torch.eye(n, device=z_hat.device, dtype=torch.bool)
        sim_self = sim_self.masked_fill(eye, -1e9)
        # Log-mean-exp of pairwise cosine similarities (Wang & Isola uniformity loss)
        rep_self = torch.logsumexp(sim_self, dim=-1) - float(np.log(n - 1))
        losses.append(rep_self.mean())

    if archive_z is not None and archive_z.numel() > 0:
        arch = F.normalize(archive_z.detach().to(device=z_hat.device, dtype=z_hat.dtype), p=2, dim=-1, eps=1e-6)
        sim_arch = (z_hat @ arch.T) / tau
        rep_arch = torch.logsumexp(sim_arch, dim=-1) - float(np.log(arch.shape[0]))
        losses.append(rep_arch.mean())

    if not losses:
        return z_hat.new_tensor(0.0)
    return sum(losses) * tau


class PolicyDiversityArchive:
    """Compact bounded archive of visited policy embeddings, action signatures, and rollout state descriptors."""

    def __init__(self, max_size: int = 128, min_action_dist: float = 0.03, min_state_dist: float = 0.05):
        self.max_size = int(max_size)
        self.min_action_dist = float(min_action_dist)
        self.min_state_dist = float(min_state_dist)
        self.embeddings: list[torch.Tensor] = []
        self.action_sigs: list[torch.Tensor] = []
        self.state_descs: list[torch.Tensor] = []
        self.returns: list[float] = []

    def __len__(self) -> int:
        return len(self.action_sigs)

    @torch.no_grad()
    def add(
        self,
        action_sig: torch.Tensor,
        embedding: torch.Tensor | None = None,
        ret: float = 0.0,
        force: bool = False,
    ) -> bool:
        """Insert a policy signature/embedding if functionally distinct enough (or force=True)."""
        sig = action_sig.detach().cpu().float().reshape(-1)
        emb = None if embedding is None else F.normalize(embedding.detach().cpu().float().reshape(-1), p=2, dim=-1)

        if (not force) and len(self.action_sigs) > 0:
            mat = torch.stack(self.action_sigs, dim=0)
            scale = max(float(sig.numel()) ** 0.5, 1.0)
            dists = torch.norm(mat - sig.unsqueeze(0), dim=-1) / scale
            if float(dists.min().item()) < self.min_action_dist:
                return False

        self.action_sigs.append(sig)
        if emb is not None:
            self.embeddings.append(emb)
        self.returns.append(float(ret))

        if len(self.action_sigs) > self.max_size:
            self.action_sigs.pop(0)
            if len(self.embeddings) > self.max_size:
                self.embeddings.pop(0)
            self.returns.pop(0)
        return True

    @torch.no_grad()
    def add_state_desc(self, state_desc: torch.Tensor | np.ndarray, force: bool = False) -> bool:
        """Insert a rollout state-trajectory descriptor [obs_min, obs_max, obs_final] if distinct."""
        desc = torch.as_tensor(state_desc, dtype=torch.float32).detach().cpu().reshape(-1)
        if (not force) and len(self.state_descs) > 0:
            mat = torch.stack(self.state_descs, dim=0)
            scale = max(float(desc.numel()) ** 0.5, 1.0)
            dists = torch.norm(mat - desc.unsqueeze(0), dim=-1) / scale
            if float(dists.min().item()) < self.min_state_dist:
                return False
        self.state_descs.append(desc)
        if len(self.state_descs) > self.max_size:
            self.state_descs.pop(0)
        return True

    @torch.no_grad()
    def get_embeddings_tensor(self, device: torch.device | str = "cpu") -> torch.Tensor | None:
        if not self.embeddings:
            return None
        return torch.stack(self.embeddings, dim=0).to(device)

    @torch.no_grad()
    def functional_novelty(self, cand_sigs: torch.Tensor, k: int = 5) -> torch.Tensor:
        """Compute k-NN behavioral novelty in bounded functional action space [N]."""
        n = cand_sigs.shape[0]
        if len(self.action_sigs) == 0 or n == 0:
            return torch.zeros(n, dtype=torch.float32)
        arch = torch.stack(self.action_sigs, dim=0)
        c = cand_sigs.detach().cpu().float()
        scale = max(float(c.shape[1]) ** 0.5, 1.0)
        dists = torch.cdist(c, arch, p=2) / scale  # [N, A]
        kk = min(int(k), arch.shape[0])
        knn_d, _ = torch.topk(dists, k=kk, dim=-1, largest=False)
        return knn_d.mean(dim=-1)

    @torch.no_grad()
    def state_novelty(self, cand_descs: torch.Tensor | np.ndarray, k: int = 5) -> torch.Tensor:
        """Compute k-NN behavioral novelty in rollout state-trajectory space [N]."""
        c = torch.as_tensor(cand_descs, dtype=torch.float32).detach().cpu()
        n = c.shape[0]
        if len(self.state_descs) == 0 or n == 0:
            return torch.zeros(n, dtype=torch.float32)
        arch = torch.stack(self.state_descs, dim=0)
        scale = max(float(c.shape[1]) ** 0.5, 1.0)
        dists = torch.cdist(c, arch, p=2) / scale
        kk = min(int(k), arch.shape[0])
        knn_d, _ = torch.topk(dists, k=kk, dim=-1, largest=False)
        return knn_d.mean(dim=-1)

    def state_dict(self) -> dict:
        return {
            "max_size": self.max_size,
            "min_action_dist": self.min_action_dist,
            "min_state_dist": self.min_state_dist,
            "embeddings": [e.clone() for e in self.embeddings],
            "action_sigs": [s.clone() for s in self.action_sigs],
            "state_descs": [d.clone() for d in self.state_descs],
            "returns": list(self.returns),
        }

    def load_state_dict(self, state: dict) -> None:
        self.max_size = int(state.get("max_size", self.max_size))
        self.min_action_dist = float(state.get("min_action_dist", self.min_action_dist))
        self.min_state_dist = float(state.get("min_state_dist", self.min_state_dist))
        self.embeddings = [e.detach().cpu().float().clone() for e in state.get("embeddings", [])]
        self.action_sigs = [s.detach().cpu().float().clone() for s in state.get("action_sigs", [])]
        self.state_descs = [d.detach().cpu().float().clone() for d in state.get("state_descs", [])]
        self.returns = [float(r) for r in state.get("returns", [])]


class MAPElitesArchive:
    """Scale-free Unstructured / Voronoi MAP-Elites archive (AURORA / CVT-style, pure raw return R).

    Maintains up to `max_elites` behaviorally diverse elites directly in normalized behavioral space
    (state-trajectory descriptor or action signature + log episode duration) with:
      - Zero hardcoded duration/excursion bin edges (automatically adapts to any env scale/horizon).
      - Pure raw return R local competition (zero tuned reward-rate exponents).
      - Standard Curiosity-weighted parent sampling (Cully & Demiris, 2018) so under-explored
        stepping-stone niches are sampled fairly without hand-tuned heuristics.
    """

    def __init__(self, max_elites: int = 25):
        self.max_elites = max(4, int(max_elites))
        # List of dicts: params (Tensor[D]), bd (Tensor[B]), ret (float), ep_len (float), visits (int), curiosity (float)
        self.elites: list[dict] = []

    def __len__(self) -> int:
        return len(self.elites)

    @staticmethod
    def build_behavior_descriptor(
        ep_len: float,
        state_desc: np.ndarray | torch.Tensor | None = None,
        action_sig: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build a compact, scale-free, magnitude-preserving behavioral descriptor in a bounded Euclidean space.

        Unlike unit L2 normalization (which blows up tiny stand-still noise across the whole sphere),
        RMS-bounded `tanh(vec / 2.5) / sqrt(D)` preserves zero-motion proximity while staying bounded
        with total L2 norm <= 1.0 across any observation dimension D.
        """
        len_feat = torch.tensor([0.60 * math.log1p(max(float(ep_len), 0.0)) / 8.0], dtype=torch.float32)
        if state_desc is not None:
            vec = torch.as_tensor(state_desc, dtype=torch.float32).detach().cpu().reshape(-1)
            vec = torch.tanh(vec / 2.5) / math.sqrt(max(int(vec.numel()), 1))
            return torch.cat([vec, len_feat], dim=0)
        if action_sig is not None and action_sig.numel() > 0:
            vec = action_sig.detach().cpu().float().reshape(-1)
            vec = torch.tanh(vec / 2.5) / math.sqrt(max(int(vec.numel()), 1))
            return torch.cat([vec, len_feat], dim=0)
        return len_feat

    def _adaptive_radius(self) -> float:
        """Scale-free local niche radius estimated from median pairwise distance of current elites."""
        if len(self.elites) < 4:
            return 0.15
        bds = torch.stack([e["bd"] for e in self.elites], dim=0)
        dists = torch.cdist(bds, bds)
        n = dists.shape[0]
        tri = dists[torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)]
        if tri.numel() == 0:
            return 0.15
        med = float(tri.median().item())
        return max(0.05, 0.30 * med)

    def nearest_index(self, bd: torch.Tensor) -> tuple[int, float]:
        if not self.elites:
            return -1, float("inf")
        bds = torch.stack([e["bd"] for e in self.elites], dim=0)
        if bds.shape[1] != bd.numel():
            # Dimension safety fallback if descriptor source ever changed.
            return 0, float("inf")
        dists = torch.cdist(bd.unsqueeze(0), bds).squeeze(0)
        idx = int(torch.argmin(dists).item())
        return idx, float(dists[idx].item())

    @torch.no_grad()
    def add_batch(
        self,
        flat_params: torch.Tensor,
        returns: torch.Tensor,
        ep_lengths: torch.Tensor | np.ndarray,
        state_descs: np.ndarray | None = None,
        action_sigs: torch.Tensor | None = None,
    ) -> int:
        """Insert policies using scale-free Voronoi local elitism on pure raw return R."""
        n = flat_params.shape[0]
        if n == 0:
            return 0
        lens = np.asarray(
            ep_lengths.detach().cpu().numpy() if hasattr(ep_lengths, "detach") else ep_lengths,
            dtype=np.float32,
        ).reshape(-1)
        rets = returns.detach().cpu().float().reshape(-1)
        updates = 0
        for i in range(n):
            sd = None if state_descs is None else state_descs[i]
            asig = None if action_sigs is None else action_sigs[i]
            ep_l = float(lens[i])
            r_val = float(rets[i].item())
            bd = self.build_behavior_descriptor(ep_l, state_desc=sd, action_sig=asig)
            entry = {
                "params": flat_params[i].detach().cpu().float().clone(),
                "bd": bd,
                "ret": r_val,
                "ep_len": ep_l,
                "visits": 0,
                "curiosity": 1.0,
            }
            if not self.elites:
                self.elites.append(entry)
                updates += 1
                continue

            j, d_min = self.nearest_index(bd)
            radius = self._adaptive_radius()
            if d_min <= radius:
                # Local Voronoi niche competition on pure raw return R (preserve emitter visits & curiosity).
                if r_val > self.elites[j]["ret"]:
                    entry["visits"] = int(self.elites[j]["visits"])
                    entry["curiosity"] = float(self.elites[j]["curiosity"])
                    self.elites[j] = entry
                    updates += 1
            elif len(self.elites) < self.max_elites:
                self.elites.append(entry)
                updates += 1
            else:
                # Archive full: expand behavioral coverage if candidate is farther than the closest existing pair.
                bds = torch.stack([e["bd"] for e in self.elites], dim=0)
                pdist = torch.cdist(bds, bds)
                pdist.fill_diagonal_(float("inf"))
                flat_min = int(torch.argmin(pdist).item())
                m = pdist.shape[0]
                a, b = flat_min // m, flat_min % m
                min_pair_d = float(pdist[a, b].item())
                if d_min > min_pair_d:
                    evict = a if self.elites[a]["ret"] <= self.elites[b]["ret"] else b
                    self.elites[evict] = entry
                    updates += 1
                elif r_val > self.elites[j]["ret"]:
                    entry["visits"] = int(self.elites[j]["visits"])
                    entry["curiosity"] = float(self.elites[j]["curiosity"])
                    self.elites[j] = entry
                    updates += 1
        return updates

    def record_emitter_outcome(self, parent_idx: int, improved_archive: bool) -> None:
        """Standard Curiosity Score update (Cully & Demiris, 2018) for the chosen parent niche."""
        if 0 <= parent_idx < len(self.elites):
            c = float(self.elites[parent_idx]["curiosity"])
            self.elites[parent_idx]["curiosity"] = min(5.0, c + 1.0) if improved_archive else max(0.2, c - 0.15)

    @torch.no_grad()
    def sample_stepping_stone(
        self,
        exclude_bd: torch.Tensor | None = None,
        extra_exclude_bds: list[torch.Tensor] | None = None,
    ) -> tuple[int, torch.Tensor] | None:
        """Sample a diverse stepping-stone parent via standard curiosity / inverse-visit weighting."""
        if not self.elites:
            return None
        cand_indices = list(range(len(self.elites)))
        excl_list = []
        if exclude_bd is not None:
            excl_list.append(exclude_bd)
        if extra_exclude_bds:
            excl_list.extend(extra_exclude_bds)
        if excl_list and len(self.elites) > 1:
            bds = torch.stack([e["bd"] for e in self.elites], dim=0)
            valid_excl = [b for b in excl_list if b.numel() == bds.shape[1]]
            if valid_excl:
                excl_mat = torch.stack(valid_excl, dim=0)
                min_dists = torch.cdist(bds, excl_mat).min(dim=1).values
                excl_r = max(1.5 * self._adaptive_radius(), float(torch.quantile(min_dists, 0.25).item()))
                far = [i for i in range(len(self.elites)) if float(min_dists[i].item()) > excl_r]
                if far:
                    cand_indices = far
                else:
                    nearest = int(torch.argmin(min_dists).item())
                    cand_indices = [i for i in range(len(self.elites)) if i != nearest]

        weights = np.array(
            [
                max(0.05, float(self.elites[i]["curiosity"]) / (1.0 + float(self.elites[i]["visits"])))
                for i in cand_indices
            ],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        chosen = int(cand_indices[int(np.random.choice(len(cand_indices), p=probs))])
        self.elites[chosen]["visits"] = int(self.elites[chosen]["visits"]) + 1
        return chosen, self.elites[chosen]["params"].clone()

    def state_dict(self) -> dict:
        return {
            "max_elites": self.max_elites,
            "elites": [
                {
                    "params": e["params"].clone(),
                    "bd": e["bd"].clone(),
                    "ret": float(e["ret"]),
                    "ep_len": float(e["ep_len"]),
                    "visits": int(e["visits"]),
                    "curiosity": float(e["curiosity"]),
                }
                for e in self.elites
            ],
        }

    def load_state_dict(self, state: dict) -> None:
        self.max_elites = max(4, int(state.get("max_elites", self.max_elites)))
        self.elites = []
        for e in state.get("elites", []):
            self.elites.append(
                {
                    "params": e["params"].detach().cpu().float().clone(),
                    "bd": e["bd"].detach().cpu().float().clone(),
                    "ret": float(e["ret"]),
                    "ep_len": float(e["ep_len"]),
                    "visits": int(e.get("visits", 0)),
                    "curiosity": float(e.get("curiosity", 1.0)),
                }
            )


class GuidedESSubspace:
    """Critic-Guided ES perturbation subspace (Maheswaranathan et al., ICML 2019).

    Tracks a sliding window of up to `max_k` unit-normalized Graph Transformer critic gradients
    g_t = ∇_θ J_critic(θ), builds an orthonormal basis U ∈ R^{D × k} via thin QR, and samples
    norm-preserving antithetic perturbations:
        eps = sqrt(1 - s) * z + sqrt(s * D / k) * (U @ c),   z ~ N(0, I_D), c ~ N(0, I_k),
    where `s` is confidence-gated by the critic's out-of-sample correlation `ema_oos_r`.
    """

    def __init__(self, max_k: int = 8):
        self.max_k = max(1, int(max_k))
        self.grads: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.grads)

    @torch.no_grad()
    def add_gradient(self, grad: torch.Tensor) -> bool:
        g = grad.detach().cpu().float().reshape(-1)
        if not torch.isfinite(g).all():
            return False
        norm = float(g.norm().item())
        if norm < 1e-8:
            return False
        self.grads.append((g / norm).clone())
        if len(self.grads) > self.max_k:
            self.grads.pop(0)
        return True

    @torch.no_grad()
    def orthonormal_basis(self) -> torch.Tensor | None:
        if not self.grads:
            return None
        mat = torch.stack(self.grads, dim=1)  # [D, m]
        q, r = torch.linalg.qr(mat, mode="reduced")
        diag = torch.diagonal(r).abs()
        keep = diag > 1e-5
        if not bool(keep.any().item()):
            return None
        return q[:, keep]

    @torch.no_grad()
    def sample_perturbations(
        self,
        num_pairs: int,
        param_dim: int,
        ema_oos_r: float,
        gate_r: float = 0.15,
        max_subspace_frac: float = 0.25,
    ) -> tuple[torch.Tensor, float]:
        z = torch.randn(num_pairs, param_dim)
        if max_subspace_frac <= 0.0 or ema_oos_r <= gate_r or not self.grads:
            return z, 0.0
        conf = min(1.0, max(0.0, (float(ema_oos_r) - float(gate_r)) / max(0.65 - float(gate_r), 1e-4)))
        s = min(0.90, max(0.0, float(max_subspace_frac) * conf))
        if s <= 1e-6:
            return z, 0.0
        basis = self.orthonormal_basis()
        if basis is None or basis.shape[1] == 0:
            return z, 0.0
        k = basis.shape[1]
        c = torch.randn(num_pairs, k)
        guided = c @ basis.T
        eps = math.sqrt(1.0 - s) * z + math.sqrt(s * (float(param_dim) / float(k))) * guided
        return eps, s

    def state_dict(self) -> dict:
        return {
            "max_k": self.max_k,
            "grads": [g.clone() for g in self.grads],
        }

    def load_state_dict(self, state: dict) -> None:
        self.max_k = max(1, int(state.get("max_k", self.max_k)))
        self.grads = [g.detach().cpu().float().clone() for g in state.get("grads", [])]


class MultiNicheEmitterPool:
    """Bandit-allocated multi-niche pure-return emitter pool (ME-ES / Progress-UCB).

    Maintains `num_emitters` persistent explorer lineages (each with its own weights, ARS momentum,
    and pure-return climb state) across non-overlapping Voronoi behavioral niches. Each iteration,
    UCB1 allocates the explorer rollout budget to whichever lineage is actively making pure-return
    progress, while retiring and re-seeding only genuinely stalled lineages.
    """

    def __init__(self, num_emitters: int = 3, ucb_c: float = 0.45, stall_limit: int = 12):
        self.num_emitters = max(1, int(num_emitters))
        self.ucb_c = float(ucb_c)
        self.stall_limit = max(2, int(stall_limit))
        self.slots: list[dict] = []
        self.active_idx: int = 0
        self.total_pulls: int = 0

    def __len__(self) -> int:
        return len(self.slots)

    def init_slots(self, init_thetas: list[torch.Tensor]) -> None:
        self.slots = []
        for idx in range(self.num_emitters):
            th = init_thetas[idx % len(init_thetas)].detach().cpu().float().clone()
            self.slots.append(
                {
                    "theta": th,
                    "v_mom": torch.zeros_like(th),
                    "best_ret": -float("inf"),
                    "stall_iters": 0,
                    "pulls": 0,
                    "ema_progress": 0.5,
                    "parent_idx": -1,
                    "improved_archive": False,
                    "last_bd": None,
                }
            )
        self.active_idx = 0
        self.total_pulls = 0

    def select_slot(self) -> int:
        if not self.slots:
            return 0
        if len(self.slots) == 1:
            self.active_idx = 0
            return 0
        for i, s in enumerate(self.slots):
            if s["pulls"] == 0:
                self.active_idx = i
                return i
        log_n = math.log(1.0 + max(1, self.total_pulls))
        best_i = 0
        best_score = -float("inf")
        for i, s in enumerate(self.slots):
            score = float(s["ema_progress"]) + self.ucb_c * math.sqrt(log_n / (1.0 + float(s["pulls"])))
            if score > best_score:
                best_score = score
                best_i = i
        self.active_idx = best_i
        return best_i

    def record_step(self, slot_idx: int, best_ret: float, mean_bd: torch.Tensor | None = None) -> bool:
        s = self.slots[slot_idx]
        s["pulls"] = int(s["pulls"]) + 1
        self.total_pulls += 1
        if mean_bd is not None:
            s["last_bd"] = mean_bd.detach().cpu().float().clone()
        cur_best = float(s["best_ret"])
        if not math.isfinite(cur_best):
            s["best_ret"] = float(best_ret)
            s["stall_iters"] = 0
            prog = 0.5
        elif float(best_ret) > cur_best + max(0.5, 0.01 * abs(cur_best)):
            s["best_ret"] = float(best_ret)
            s["stall_iters"] = 0
            s["improved_archive"] = True
            prog = 1.0
        else:
            s["stall_iters"] = int(s["stall_iters"]) + 1
            prog = 0.0
        s["ema_progress"] = 0.75 * float(s["ema_progress"]) + 0.25 * prog
        return int(s["stall_iters"]) >= self.stall_limit

    def reseed_slot(self, slot_idx: int, new_theta: torch.Tensor, parent_idx: int = -1) -> None:
        th = new_theta.detach().cpu().float().clone()
        self.slots[slot_idx] = {
            "theta": th,
            "v_mom": torch.zeros_like(th),
            "best_ret": -float("inf"),
            "stall_iters": 0,
            "pulls": 0,
            "ema_progress": 0.5,
            "parent_idx": int(parent_idx),
            "improved_archive": False,
            "last_bd": None,
        }

    def other_bds(self, exclude_slot_idx: int) -> list[torch.Tensor]:
        out = []
        for i, s in enumerate(self.slots):
            if i != exclude_slot_idx and s.get("last_bd") is not None:
                out.append(s["last_bd"])
        return out

    def state_dict(self) -> dict:
        return {
            "num_emitters": self.num_emitters,
            "ucb_c": self.ucb_c,
            "stall_limit": self.stall_limit,
            "active_idx": int(self.active_idx),
            "total_pulls": int(self.total_pulls),
            "slots": [
                {
                    "theta": s["theta"].clone(),
                    "v_mom": s["v_mom"].clone(),
                    "best_ret": float(s["best_ret"]),
                    "stall_iters": int(s["stall_iters"]),
                    "pulls": int(s["pulls"]),
                    "ema_progress": float(s["ema_progress"]),
                    "parent_idx": int(s["parent_idx"]),
                    "improved_archive": bool(s["improved_archive"]),
                    "last_bd": None if s["last_bd"] is None else s["last_bd"].clone(),
                }
                for s in self.slots
            ],
        }

    def load_state_dict(self, state: dict) -> None:
        self.num_emitters = max(1, int(state.get("num_emitters", self.num_emitters)))
        self.ucb_c = float(state.get("ucb_c", self.ucb_c))
        self.stall_limit = max(2, int(state.get("stall_limit", self.stall_limit)))
        self.active_idx = int(state.get("active_idx", 0))
        self.total_pulls = int(state.get("total_pulls", 0))
        self.slots = []
        for s in state.get("slots", []):
            self.slots.append(
                {
                    "theta": s["theta"].detach().cpu().float().clone(),
                    "v_mom": s["v_mom"].detach().cpu().float().clone(),
                    "best_ret": float(s["best_ret"]),
                    "stall_iters": int(s["stall_iters"]),
                    "pulls": int(s["pulls"]),
                    "ema_progress": float(s["ema_progress"]),
                    "parent_idx": int(s["parent_idx"]),
                    "improved_archive": bool(s["improved_archive"]),
                    "last_bd": None if s.get("last_bd") is None else s["last_bd"].detach().cpu().float().clone(),
                }
            )


def subset_mutation_alpha(p: float, sigma0: float) -> tuple[float, float]:
    """Exact single-parameter VP-SDE mixing coefficients (keep_coeff, fresh_coeff) for subset fraction p in (0, 1].

    Given target constant expected functional step size sigma0 in (0, 1), defines:
        theta'_i = keep * theta_i + alpha * theta_target_i    for i in selected subset (fraction p)
        theta'_i = theta_i                                    otherwise
    where keep = sqrt(1 - alpha^2) preserves per-parameter variance identically for all p, and solving
        p * 2 * (1 - sqrt(1 - alpha^2)) = 2 * (1 - sqrt(1 - sigma0^2))
    gives u = min(1.0, (1 - sqrt(1 - sigma0^2)) / p), keep = 1 - u, alpha = sqrt(2u - u^2):
      - p = 1.0 (full network):     alpha = sigma0 (small delta across all weights)
      - p in (p_sat, 1.0) (chunks): alpha ~ sigma0 / sqrt(p), EXACT constant expected squared change
      - p <= p_sat (tiny subset):   alpha = 1.0, keep = 0.0 (complete replacement of that small subset!)
    """
    s0 = float(np.clip(sigma0, 1e-4, 0.9999))
    pf = float(np.clip(p, 1e-6, 1.0))
    u = min(1.0, (1.0 - math.sqrt(max(0.0, 1.0 - s0 * s0))) / pf)
    keep = max(0.0, 1.0 - u)
    alpha = math.sqrt(max(0.0, 2.0 * u - u * u))
    return keep, alpha


def _sample_structured_subset_mask(
    graph_spec,
    target_frac: float,
    mode: str,
) -> torch.Tensor:
    """Build a binary parameter mask [D] with approximate active fraction target_frac using PolicyGraphSpec topology.

    Modes:
      - 'neurons': select a random subset of hidden neurons (masking incoming rows, biases, and outgoing columns).
      - 'layer_head': select a random layer or subset of output-actuator rows (preserving hidden features).
      - 'weights': random sparse mask over individual parameters.
    """
    d_tot = int(graph_spec.total_params)
    mask = torch.zeros(d_tot, dtype=torch.bool)
    slices = list(getattr(graph_spec, "param_slices", []))
    if (not slices) or target_frac >= 0.995:
        mask.fill_(True)
        return mask

    if mode == "neurons" and len(slices) >= 2:
        n_hidden_layers = len(slices) - 1
        if float(torch.rand(1).item()) < 0.60:
            hl_indices = [int(torch.randint(0, n_hidden_layers, (1,)).item())]
            layer_param_frac = max(
                1e-4,
                float(
                    (slices[hl_indices[0]].w_end - slices[hl_indices[0]].w_start)
                    + (slices[hl_indices[0]].b_end - slices[hl_indices[0]].b_start)
                    + (slices[hl_indices[0] + 1].w_end - slices[hl_indices[0] + 1].w_start)
                )
                / float(d_tot),
            )
            q_layer = min(1.0, target_frac / layer_param_frac)
        else:
            hl_indices = list(range(n_hidden_layers))
            q_layer = min(1.0, target_frac * 0.65)

        for hl in hl_indices:
            sl_in = slices[hl]
            sl_out = slices[hl + 1]
            n_u = int(sl_in.out_dim)
            k_u = max(1, min(n_u, int(round(q_layer * n_u))))
            chosen = torch.randperm(n_u)[:k_u]
            w_in_m = torch.zeros((sl_in.out_dim, sl_in.in_dim * sl_in.spatial_size), dtype=torch.bool)
            w_in_m[chosen, :] = True
            mask[sl_in.w_start : sl_in.w_end] |= w_in_m.reshape(-1)
            b_m = torch.zeros(sl_in.out_dim, dtype=torch.bool)
            b_m[chosen] = True
            mask[sl_in.b_start : sl_in.b_end] |= b_m
            w_out_m = torch.zeros((sl_out.out_dim, sl_out.in_dim, sl_out.spatial_size), dtype=torch.bool)
            w_out_m[:, chosen, :] = True
            mask[sl_out.w_start : sl_out.w_end] |= w_out_m.reshape(-1)
        if mask.any():
            return mask

    if mode == "layer_head":
        if float(torch.rand(1).item()) < 0.60:
            sl = slices[-1]
        else:
            sl = slices[int(torch.randint(0, len(slices), (1,)).item())]
        sl_frac = max(1e-4, float((sl.w_end - sl.w_start) + (sl.b_end - sl.b_start)) / float(d_tot))
        q_rows = min(1.0, target_frac / sl_frac)
        n_out = int(sl.out_dim)
        k_out = max(1, min(n_out, int(round(q_rows * n_out))))
        chosen = torch.randperm(n_out)[:k_out]
        w_m = torch.zeros((sl.out_dim, sl.in_dim * sl.spatial_size), dtype=torch.bool)
        w_m[chosen, :] = True
        mask[sl.w_start : sl.w_end] |= w_m.reshape(-1)
        b_m = torch.zeros(sl.out_dim, dtype=torch.bool)
        b_m[chosen] = True
        mask[sl.b_start : sl.b_end] |= b_m
        if mask.any():
            return mask

    k_w = max(1, min(d_tot, int(round(target_frac * d_tot))))
    if k_w >= d_tot:
        mask.fill_(True)
    else:
        mask[torch.randperm(d_tot)[:k_w]] = True
    return mask


def generate_constant_energy_subset_mutations(
    parents: torch.Tensor,
    num_mutations: int,
    graph_spec,
    sigma0: float = 0.12,
    param_scale: torch.Tensor | None = None,
    fresh_targets: torch.Tensor | None = None,
    p_min: float | None = None,
    crossover_prob: float = 0.20,
    sigma_min: float | None = None,
    sigma_max: float | None = None,
) -> torch.Tensor:
    """Generate diverse multi-scale subset mutations governed by a constant-energy parameter sigma0
    (or a stratified log-uniform energy continuum [sigma_min, sigma_max] spanning micro-refinements to near-random).

    For each candidate:
      1. Draws target energy sigma0_i (fixed sigma0, or stratified log-uniform in [sigma_min, sigma_max]).
      2. Draws a random subset fraction p log-uniformly across [p_min_i, 1.0] (ranging from tiny surgical subsets
         where alpha(p) = 1.0 complete replacement up to full-network deltas where alpha(1) = sigma0_i).
      3. Picks a structured mask granularity ('neurons' 45%, 'layer_head' 25%, 'weights' 30%).
      4. Computes exact active fraction p_actual = mask.float().mean() and derives exact variance-preserving
         mixing coefficients (keep, alpha) = subset_mutation_alpha(p_actual, sigma0_i).
      5. Replaces the masked subset via theta'_m = keep * theta_m + alpha * target_m, where target is either
         a scale-matched fresh random draw or (with crossover_prob when >=2 parents) another diverse parent actor.
    """
    if num_mutations <= 0:
        return torch.zeros((0, int(graph_spec.total_params)), dtype=torch.float32)
    parents_2d = parents.unsqueeze(0) if parents.ndim == 1 else parents
    parents_cpu = parents_2d.detach().cpu().float()
    n_parents, d_tot = int(parents_cpu.shape[0]), int(parents_cpu.shape[1])

    use_continuum = (sigma_min is not None) and (sigma_max is not None) and (float(sigma_max) > float(sigma_min))
    if use_continuum:
        lo_s = float(np.clip(sigma_min, 1e-3, 0.995))
        hi_s = float(np.clip(sigma_max, lo_s + 1e-4, 0.999))
        log_s_lo, log_s_hi = math.log(lo_s), math.log(hi_s)
        # Stratified log-uniform across the batch (shuffled so every parent sees the full energy continuum)
        strata = (torch.arange(num_mutations, dtype=torch.float32) + torch.rand(num_mutations)) / float(num_mutations)
        perm_s = torch.randperm(num_mutations)
        sigmas_i = [math.exp(log_s_lo + float(strata[int(perm_s[k])].item()) * (log_s_hi - log_s_lo)) for k in range(num_mutations)]
    else:
        sigmas_i = [float(np.clip(sigma0, 1e-3, 0.999))] * num_mutations

    slices = list(getattr(graph_spec, "param_slices", []))

    out = []
    for i in range(num_mutations):
        base_idx = i % n_parents
        base = parents_cpu[base_idx]
        s0 = sigmas_i[i]
        p_sat = 1.0 - math.sqrt(max(0.0, 1.0 - s0 * s0))
        lo_p = float(np.clip(p_min if p_min is not None else max(0.005, 0.5 * p_sat), 1.0 / max(1, d_tot), 1.0))
        log_lo = math.log(lo_p)

        p_target = math.exp(log_lo + float(torch.rand(1).item()) * (0.0 - log_lo))
        r_mode = float(torch.rand(1).item())
        if r_mode < 0.45:
            mode = "neurons"
        elif r_mode < 0.70:
            mode = "layer_head"
        else:
            mode = "weights"

        mask = _sample_structured_subset_mask(graph_spec, target_frac=p_target, mode=mode)
        p_actual = max(1.0 / float(d_tot), float(mask.float().mean().item()))
        keep, alpha = subset_mutation_alpha(p_actual, s0)

        use_xover = (n_parents >= 2) and (float(torch.rand(1).item()) < crossover_prob)
        if use_xover:
            other_choices = [j for j in range(n_parents) if j != base_idx]
            target = parents_cpu[other_choices[int(torch.randint(0, len(other_choices), (1,)).item())]]
        elif fresh_targets is not None and fresh_targets.shape[0] > 0:
            target = fresh_targets[i % fresh_targets.shape[0]].detach().cpu().float()
        else:
            target = torch.randn(d_tot, dtype=torch.float32)
            if slices:
                for sl in slices:
                    w_rms = float(base[sl.w_start : sl.w_end].pow(2).mean().sqrt().item())
                    w_ref = float(param_scale[sl.w_start : sl.w_end].mean().item()) if param_scale is not None else (1.0 / math.sqrt(max(1, sl.in_dim)))
                    target[sl.w_start : sl.w_end].mul_(max(w_rms, 0.5 * w_ref))
                    b_rms = float(base[sl.b_start : sl.b_end].pow(2).mean().sqrt().item())
                    b_ref = float(param_scale[sl.b_start : sl.b_end].mean().item()) if param_scale is not None else 0.1
                    target[sl.b_start : sl.b_end].mul_(max(b_rms, 0.25 * b_ref))
            elif param_scale is not None:
                target = target * param_scale.detach().cpu().float()

        child = base.clone()
        child[mask] = keep * base[mask] + alpha * target[mask]
        out.append(child)

    return torch.stack(out, dim=0)


@torch.no_grad()
def compute_action_signatures_hetero(
    specs: Sequence,
    flat_params_list: Sequence[torch.Tensor],
    ref_obs: torch.Tensor,
    action_type: str,
    obs_mean: np.ndarray | None = None,
    obs_std: np.ndarray | None = None,
) -> torch.Tensor:
    """Architecture-agnostic behavioral signatures [N, M * A] on shared ref_obs via architecture bucketing."""
    from policy_nas import group_by_arch
    from strategy_critic_model import batched_policy_action_dist

    n = len(flat_params_list)
    if n == 0 or ref_obs.numel() == 0:
        return torch.zeros((n, 1), dtype=torch.float32)
    x = ref_obs.detach().cpu().float()
    if obs_mean is not None and obs_std is not None:
        m = torch.as_tensor(obs_mean, dtype=torch.float32)
        s = torch.as_tensor(obs_std, dtype=torch.float32).clamp(min=1e-6)
        x = ((x - m) / s).clamp(-5.0, 5.0)
    m_states = int(x.shape[0])
    act_dim = int(specs[0].layer_dims[-1])
    out = torch.empty((n, m_states * act_dim), dtype=torch.float32)
    for b_spec, idxs in group_by_arch(specs):
        sub_p = torch.stack([flat_params_list[i].detach().cpu().float() for i in idxs], dim=0)
        acts = batched_policy_action_dist(sub_p, b_spec, x, action_type)  # [B, M, A]
        acts_flat = acts.reshape(len(idxs), m_states * act_dim)
        for loc_i, orig_i in enumerate(idxs):
            out[orig_i] = acts_flat[loc_i]
    return out


class DiverseElitePopulation:
    """Simple Top-K functionally diverse elite population for unified off-policy pool search.

    Maintains up to `max_size` highest-return policies from history that are behaviorally distinct
    on shared reference observations (immune to hidden-neuron permutation symmetries AND invariant
    to differing NAS architectures). Serves as the single persistent parent pool for continuum
    weight mutations, function-preserving NAS structural mutations, and Off-Policy Population GPI.
    """

    def __init__(self, max_size: int = 12, min_sig_dist: float = 0.08):
        self.max_size = max(2, int(max_size))
        self.min_sig_dist = float(min_sig_dist)
        self.members: list[dict] = []

    def __len__(self) -> int:
        return len(self.members)

    @torch.no_grad()
    def add_batch(
        self,
        flat_params: torch.Tensor | Sequence[torch.Tensor],
        returns: torch.Tensor,
        signatures: torch.Tensor | None = None,
        arch_dicts: Sequence[dict | None] | None = None,
    ) -> int:
        """Insert a batch of evaluated policies, keeping the best policy per behavioral niche up to max_size."""
        n_pols = int(flat_params.shape[0]) if isinstance(flat_params, torch.Tensor) else len(flat_params)
        if n_pols == 0:
            return 0
        r_cpu = returns.detach().cpu().float().reshape(-1)
        s_cpu = None if signatures is None else signatures.detach().cpu().float()

        order = torch.argsort(r_cpu, descending=True).tolist()
        added = 0
        for idx in order:
            p = flat_params[idx].detach().cpu().float().clone()
            r = float(r_cpu[idx].item())
            sig = None if s_cpu is None else s_cpu[idx].reshape(-1).clone()
            ad = None if (arch_dicts is None or idx >= len(arch_dicts) or arch_dicts[idx] is None) else dict(arch_dicts[idx])

            match_i = -1
            best_d = float("inf")
            if sig is not None and len(self.members) > 0:
                for mi, m in enumerate(self.members):
                    msig = m.get("sig")
                    if msig is None or msig.shape != sig.shape:
                        continue
                    d = float((sig - msig).abs().mean().item())
                    if d < best_d:
                        best_d = d
                        match_i = mi

            entry = {"params": p, "ret": r, "sig": sig}
            if ad is not None:
                entry["arch_dict"] = ad
            if match_i >= 0 and best_d < self.min_sig_dist:
                if r > float(self.members[match_i]["ret"]):
                    self.members[match_i] = entry
                    added += 1
            else:
                self.members.append(entry)
                added += 1

        self.members.sort(key=lambda m: float(m["ret"]), reverse=True)
        if len(self.members) > self.max_size:
            self.members = self.members[: self.max_size]
        return added

    def get_params_tensor(self, incumbent_theta: torch.Tensor | None = None) -> torch.Tensor:
        """Return stacked population parameters [<=K, P] on CPU, placing incumbent_theta first if provided."""
        out: list[torch.Tensor] = []
        inc = None if incumbent_theta is None else incumbent_theta.detach().cpu().float()
        if inc is not None:
            out.append(inc.clone())
        for m in self.members:
            mp = m["params"]
            if inc is not None and mp.shape == inc.shape and float((mp - inc).abs().max().item()) < 1e-6:
                continue
            out.append(mp.clone())
            if len(out) >= self.max_size:
                break
        if not out:
            return torch.zeros((0, 0), dtype=torch.float32)
        return torch.stack(out, dim=0)

    def get_members_hetero(
        self,
        incumbent_theta: torch.Tensor | None = None,
        incumbent_arch_dict: dict | None = None,
    ) -> tuple[list[torch.Tensor], list[dict | None]]:
        """Return `(params_list, arch_dicts_list)` for variable-architecture NAS populations."""
        p_out: list[torch.Tensor] = []
        a_out: list[dict | None] = []
        inc = None if incumbent_theta is None else incumbent_theta.detach().cpu().float()
        if inc is not None:
            p_out.append(inc.clone())
            a_out.append(None if incumbent_arch_dict is None else dict(incumbent_arch_dict))
        for m in self.members:
            mp = m["params"]
            mad = m.get("arch_dict")
            if (
                inc is not None
                and mp.shape == inc.shape
                and mad == incumbent_arch_dict
                and float((mp - inc).abs().max().item()) < 1e-6
            ):
                continue
            p_out.append(mp.clone())
            a_out.append(None if mad is None else dict(mad))
            if len(p_out) >= self.max_size:
                break
        return p_out, a_out

    def state_dict(self) -> dict:
        members_sd = []
        for m in self.members:
            item = {
                "params": m["params"].clone(),
                "ret": float(m["ret"]),
                "sig": None if m["sig"] is None else m["sig"].clone(),
            }
            if m.get("arch_dict") is not None:
                item["arch_dict"] = dict(m["arch_dict"])
            members_sd.append(item)
        return {
            "max_size": self.max_size,
            "min_sig_dist": self.min_sig_dist,
            "members": members_sd,
        }

    def load_state_dict(self, state: dict) -> None:
        self.max_size = max(2, int(state.get("max_size", self.max_size)))
        self.min_sig_dist = float(state.get("min_sig_dist", self.min_sig_dist))
        self.members = []
        for m in state.get("members", []):
            item = {
                "params": m["params"].detach().cpu().float().clone(),
                "ret": float(m["ret"]),
                "sig": None if m.get("sig") is None else m["sig"].detach().cpu().float().clone(),
            }
            if m.get("arch_dict") is not None:
                item["arch_dict"] = dict(m["arch_dict"])
            self.members.append(item)




