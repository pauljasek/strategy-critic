import torch


class PolicyReplayBuffer:
    """CPU ring buffer storing evaluated (flat_policy_params, mean_return) pairs for critic training."""

    def __init__(self, capacity: int, param_dim: int):
        self.capacity = int(capacity)
        self.param_dim = int(param_dim)
        self.params = torch.zeros(self.capacity, self.param_dim, dtype=torch.float32)
        self.returns = torch.zeros(self.capacity, dtype=torch.float32)
        self.ages = torch.zeros(self.capacity, dtype=torch.long)
        self.step_counter = 0
        self.size = 0
        self.write_idx = 0

    def __len__(self) -> int:
        return self.size

    def add_batch(self, params_batch: torch.Tensor, returns_batch: torch.Tensor) -> None:
        params_cpu = params_batch.detach().to(device="cpu", dtype=torch.float32)
        returns_cpu = returns_batch.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if params_cpu.shape[0] != returns_cpu.shape[0]:
            raise ValueError(
                f"Batch size mismatch: params has {params_cpu.shape[0]}, returns has {returns_cpu.shape[0]}."
            )
        if params_cpu.shape[1] != self.param_dim:
            raise ValueError(
                f"Expected param_dim {self.param_dim}, got {params_cpu.shape[1]}."
            )

        self.step_counter += 1
        n = params_cpu.shape[0]
        age_vals = torch.full((n,), self.step_counter, dtype=torch.long)

        if n >= self.capacity:
            self.params.copy_(params_cpu[-self.capacity :])
            self.returns.copy_(returns_cpu[-self.capacity :])
            self.ages.copy_(age_vals[-self.capacity :])
            self.size = self.capacity
            self.write_idx = 0
            return

        end = self.write_idx + n
        if end <= self.capacity:
            self.params[self.write_idx : end].copy_(params_cpu)
            self.returns[self.write_idx : end].copy_(returns_cpu)
            self.ages[self.write_idx : end].copy_(age_vals)
        else:
            first = self.capacity - self.write_idx
            self.params[self.write_idx :].copy_(params_cpu[:first])
            self.returns[self.write_idx :].copy_(returns_cpu[:first])
            self.ages[self.write_idx :].copy_(age_vals[:first])
            rem = n - first
            self.params[:rem].copy_(params_cpu[first:])
            self.returns[:rem].copy_(returns_cpu[first:])
            self.ages[:rem].copy_(age_vals[first:])

        self.write_idx = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def return_stats(self) -> tuple[float, float]:
        if self.size == 0:
            return 0.0, 1.0
        vals = self.returns[: self.size]
        mean = float(vals.mean().item())
        std = float(vals.std(unbiased=False).item())
        return mean, max(std, 1.0)

    def sample_batch(self, batch_size: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty PolicyReplayBuffer.")
        replace = batch_size > self.size
        if replace:
            indices = torch.randint(0, self.size, (batch_size,))
        else:
            indices = torch.randperm(self.size)[:batch_size]
        return self.params[indices].to(device), self.returns[indices].to(device)

    def sample_frontier_batch(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        recent_frac: float = 0.35,
        elite_frac: float = 0.35,
        recent_window_steps: int = 2,
        elite_top_frac: float = 0.20,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a frontier-prioritized minibatch mixing recent, top-elite, and global uniform policies.

        Keeps the critic sharp around the current optimization frontier and recent OOD boundaries
        while preventing catastrophic forgetting across the global weight-space landscape.
        """
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty PolicyReplayBuffer.")
        if self.size <= batch_size:
            idx = torch.randperm(self.size)
            return self.params[idx].to(device), self.returns[idx].to(device)

        n_recent = int(round(batch_size * recent_frac))
        n_elite = int(round(batch_size * elite_frac))
        n_uniform = max(0, batch_size - n_recent - n_elite)

        idx_parts = []
        if n_recent > 0:
            min_age = max(1, self.step_counter - recent_window_steps + 1)
            recent_pool = torch.nonzero(self.ages[: self.size] >= min_age, as_tuple=False).reshape(-1)
            if recent_pool.numel() > 0:
                pick = recent_pool[torch.randint(0, recent_pool.numel(), (n_recent,))]
                idx_parts.append(pick)
            else:
                n_uniform += n_recent

        if n_elite > 0:
            k_elite = max(min(8, self.size), int(round(self.size * elite_top_frac)))
            _, elite_pool = torch.topk(self.returns[: self.size], k=k_elite)
            pick = elite_pool[torch.randint(0, elite_pool.numel(), (n_elite,))]
            idx_parts.append(pick)

        if n_uniform > 0:
            idx_parts.append(torch.randint(0, self.size, (n_uniform,)))

        indices = torch.cat(idx_parts, dim=0)
        indices = indices[torch.randperm(indices.numel())]
        return self.params[indices].to(device), self.returns[indices].to(device)

    def iter_minibatches(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        max_samples: int | None = None,
    ):
        if self.size == 0:
            return
        indices = torch.randperm(self.size)
        if max_samples is not None and max_samples < self.size:
            indices = indices[:max_samples]
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            yield self.params[batch_idx].to(device), self.returns[batch_idx].to(device)

    def top_k(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("Cannot query top_k on an empty PolicyReplayBuffer.")
        k = min(int(k), self.size)
        vals, idx = torch.topk(self.returns[: self.size], k=k)
        return self.params[idx].clone(), vals.clone()

    def state_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "param_dim": self.param_dim,
            "params": self.params[: self.size].clone(),
            "returns": self.returns[: self.size].clone(),
            "ages": self.ages[: self.size].clone(),
            "step_counter": self.step_counter,
            "size": self.size,
            "write_idx": self.write_idx,
        }

    def load_state_dict(self, state: dict) -> None:
        size = int(state["size"])
        if size > self.capacity:
            raise ValueError(f"Saved buffer size {size} exceeds capacity {self.capacity}.")
        self.params[:size].copy_(state["params"])
        self.returns[:size].copy_(state["returns"])
        if "ages" in state:
            self.ages[:size].copy_(state["ages"])
        self.step_counter = int(state.get("step_counter", 0))
        self.size = size
        self.write_idx = int(state["write_idx"]) % self.capacity


class AntitheticPairBuffer:
    """CPU ring buffer storing evaluated antithetic pairs ((theta+d, theta-d), (r+, r-)) for Sobolev critic training."""

    def __init__(self, capacity: int, param_dim: int):
        self.capacity = int(capacity)
        self.param_dim = int(param_dim)
        self.pos_params = torch.zeros(self.capacity, self.param_dim, dtype=torch.float32)
        self.neg_params = torch.zeros(self.capacity, self.param_dim, dtype=torch.float32)
        self.pos_returns = torch.zeros(self.capacity, dtype=torch.float32)
        self.neg_returns = torch.zeros(self.capacity, dtype=torch.float32)
        self.size = 0
        self.write_idx = 0

    def __len__(self) -> int:
        return self.size

    def add_pairs(
        self,
        pos_params: torch.Tensor,
        neg_params: torch.Tensor,
        pos_returns: torch.Tensor,
        neg_returns: torch.Tensor,
    ) -> None:
        n = pos_params.shape[0]
        if n == 0:
            return
        pp = pos_params.detach().to(device="cpu", dtype=torch.float32)
        np_ = neg_params.detach().to(device="cpu", dtype=torch.float32)
        pr = pos_returns.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        nr = neg_returns.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if n >= self.capacity:
            self.pos_params.copy_(pp[-self.capacity :])
            self.neg_params.copy_(np_[-self.capacity :])
            self.pos_returns.copy_(pr[-self.capacity :])
            self.neg_returns.copy_(nr[-self.capacity :])
            self.size = self.capacity
            self.write_idx = 0
            return
        end = self.write_idx + n
        if end <= self.capacity:
            self.pos_params[self.write_idx : end].copy_(pp)
            self.neg_params[self.write_idx : end].copy_(np_)
            self.pos_returns[self.write_idx : end].copy_(pr)
            self.neg_returns[self.write_idx : end].copy_(nr)
        else:
            first = self.capacity - self.write_idx
            self.pos_params[self.write_idx :].copy_(pp[:first])
            self.neg_params[self.write_idx :].copy_(np_[:first])
            self.pos_returns[self.write_idx :].copy_(pr[:first])
            self.neg_returns[self.write_idx :].copy_(nr[:first])
            rem = n - first
            self.pos_params[:rem].copy_(pp[first:])
            self.neg_params[:rem].copy_(np_[first:])
            self.pos_returns[:rem].copy_(pr[first:])
            self.neg_returns[:rem].copy_(nr[first:])
        self.write_idx = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample_pairs(
        self,
        num_pairs: int,
        device: torch.device | str = "cpu",
        recent_bias: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("Cannot sample from empty AntitheticPairBuffer.")
        k = min(int(num_pairs), self.size)
        n_recent = int(round(k * recent_bias))
        n_rand = k - n_recent
        parts = []
        if n_recent > 0:
            win = min(self.size, max(k * 2, 32))
            recent_idx = (torch.arange(self.write_idx - win, self.write_idx) % self.size)
            pick = recent_idx[torch.randint(0, recent_idx.numel(), (n_recent,))]
            parts.append(pick)
        if n_rand > 0:
            parts.append(torch.randint(0, self.size, (n_rand,)))
        idx = torch.cat(parts, dim=0)
        return (
            self.pos_params[idx].to(device),
            self.neg_params[idx].to(device),
            self.pos_returns[idx].to(device),
            self.neg_returns[idx].to(device),
        )

