import torch


class PolicyReplayBuffer:
    """CPU ring buffer storing evaluated (flat_policy_params, mean_return) pairs for critic training."""

    def __init__(self, capacity: int, param_dim: int):
        self.capacity = int(capacity)
        self.param_dim = int(param_dim)
        self.params = torch.zeros(self.capacity, self.param_dim, dtype=torch.float32)
        self.returns = torch.zeros(self.capacity, dtype=torch.float32)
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

        n = params_cpu.shape[0]
        if n >= self.capacity:
            self.params.copy_(params_cpu[-self.capacity :])
            self.returns.copy_(returns_cpu[-self.capacity :])
            self.size = self.capacity
            self.write_idx = 0
            return

        end = self.write_idx + n
        if end <= self.capacity:
            self.params[self.write_idx : end].copy_(params_cpu)
            self.returns[self.write_idx : end].copy_(returns_cpu)
        else:
            first = self.capacity - self.write_idx
            self.params[self.write_idx :].copy_(params_cpu[:first])
            self.returns[self.write_idx :].copy_(returns_cpu[:first])
            rem = n - first
            self.params[:rem].copy_(params_cpu[first:])
            self.returns[:rem].copy_(returns_cpu[first:])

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
            "size": self.size,
            "write_idx": self.write_idx if self.size < self.capacity else self.write_idx,
        }

    def load_state_dict(self, state: dict) -> None:
        size = int(state["size"])
        if size > self.capacity:
            raise ValueError(f"Saved buffer size {size} exceeds capacity {self.capacity}.")
        self.params[:size].copy_(state["params"])
        self.returns[:size].copy_(state["returns"])
        self.size = size
        self.write_idx = int(state["write_idx"]) % self.capacity
