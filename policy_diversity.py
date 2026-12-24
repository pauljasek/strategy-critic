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

