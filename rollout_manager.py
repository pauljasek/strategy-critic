import multiprocessing
from typing import Sequence
import gymnasium as gym
import numpy as np


_WORKER_ENVS: dict[str, gym.Env] = {}


def _init_worker():
    pass


def _get_worker_env(env_id: str) -> gym.Env:
    env = _WORKER_ENVS.get(env_id)
    if env is None:
        env = gym.make(env_id)
        _WORKER_ENVS[env_id] = env
    return env


def _np_activation(x: np.ndarray, name: str) -> np.ndarray:
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "silu":
        return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    if name == "gelu":
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x * x * x)))
    raise ValueError(f"Unsupported activation '{name}'.")


class _NumpyMLPPolicy:
    """Zero-overhead NumPy policy runner built from flat canonical PolicyModel parameters."""

    def __init__(
        self,
        flat_params: np.ndarray,
        layer_dims: tuple[int, ...],
        activation: str,
        deterministic: bool,
        rng: np.random.Generator,
        action_temperature: float = 1.0,
    ):
        self.activation = activation
        self.deterministic = deterministic
        self.rng = rng
        self.action_temperature = max(float(action_temperature), 1e-4)
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []
        cursor = 0
        for i in range(len(layer_dims) - 1):
            in_d, out_d = layer_dims[i], layer_dims[i + 1]
            w_size = out_d * in_d
            w = flat_params[cursor : cursor + w_size].reshape(out_d, in_d)
            cursor += w_size
            b = flat_params[cursor : cursor + out_d]
            cursor += out_d
            self.layers.append((w, b))

    def __call__(self, obs: np.ndarray) -> int:
        x = np.asarray(obs, dtype=np.float32)
        for idx, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if idx < len(self.layers) - 1:
                x = _np_activation(x, self.activation)
        if self.deterministic:
            return int(np.argmax(x))
        scaled = x / self.action_temperature
        x_shift = scaled - np.max(scaled)
        probs = np.exp(x_shift)
        probs /= np.sum(probs)
        return int(self.rng.choice(len(probs), p=probs))


def rollout_worker_fn(args):
    env_id, payload, episodes, env_seed, action_seed, collect_trajectories = args
    env = _get_worker_env(env_id)

    if isinstance(payload, tuple) and len(payload) == 5 and payload[0] == "flat_mlp":
        _, flat_params, spec_dict, deterministic, action_temp = payload
        rng = np.random.default_rng(action_seed)
        policy = _NumpyMLPPolicy(
            flat_params=flat_params,
            layer_dims=tuple(spec_dict["layer_dims"]),
            activation=spec_dict["activation"],
            deterministic=bool(deterministic),
            rng=rng,
            action_temperature=float(action_temp),
        )
    else:
        policy = payload

    trajectories = []
    returns = []

    for ep in range(episodes):
        ep_seed = None if env_seed is None else int(env_seed) + ep
        obs, info = env.reset(seed=ep_seed)
        steps = [] if collect_trajectories else None
        total_return = 0.0

        while True:
            action = policy(obs) if policy is not None else int(env.action_space.sample())
            next_obs, reward, terminated, truncated, info = env.step(action)
            total_return += float(reward)

            if collect_trajectories:
                steps.append((obs, next_obs, action, reward, terminated, truncated))

            obs = next_obs
            if terminated or truncated:
                break

        returns.append(total_return)
        if collect_trajectories:
            traj = {
                "obs": np.array([d[0] for d in steps], dtype=np.float32),
                "next_obs": np.array([d[1] for d in steps], dtype=np.float32),
                "action": np.array([d[2] for d in steps], dtype=np.float32),
                "reward": np.array([d[3] for d in steps], dtype=np.float32),
                "terminated": np.array([d[4] for d in steps], dtype=np.float32),
                "truncated": np.array([d[5] for d in steps], dtype=np.float32),
            }
            trajectories.append(traj)

    return trajectories, float(np.mean(returns)), returns


class RolloutManager:
    """Evaluates distinct policies across a reusable worker pool with zero PyTorch FD sharing."""

    def __init__(self, num_rollout_workers: int = 4, env_id: str = "CartPole-v1"):
        self.num_rollout_workers = max(1, int(num_rollout_workers))
        self.env_id = env_id
        self.pool = None
        if self.num_rollout_workers > 1:
            ctx = multiprocessing.get_context("spawn")
            self.pool = ctx.Pool(
                processes=self.num_rollout_workers,
                initializer=_init_worker,
            )

    def _convert_trajs(self, trajs: list[dict]) -> list[dict]:
        import torch

        return [{k: torch.from_numpy(v) for k, v in t.items()} for t in trajs]

    def rollout_flat(
        self,
        flat_params_cpu,
        layer_dims: Sequence[int],
        activation: str = "tanh",
        deterministic: bool = False,
        episodes_per_policy: int = 1,
        base_seed: int | None = None,
        collect_trajectories: bool = False,
        env_id: str | None = None,
        shared_env_seeds: bool = False,
        action_temperature: float = 1.0,
    ) -> tuple[list[dict], list[float], list[list[float]]]:
        """Fast FD-leak-free rollout of canonical flat PolicyModel parameters using pure NumPy workers.

        When `shared_env_seeds=True` (Common Random Numbers), every policy in the batch starts
        from the same initial environment seeds `(base_seed + 0 .. base_seed + episodes - 1)`,
        reducing variance for pairwise policy comparisons while keeping independent action RNGs.
        """
        arr = np.asarray(
            flat_params_cpu.detach().cpu().numpy() if hasattr(flat_params_cpu, "detach") else flat_params_cpu,
            dtype=np.float32,
        )
        if arr.ndim == 1:
            arr = arr[None, :]
        spec_dict = {"layer_dims": tuple(int(d) for d in layer_dims), "activation": activation}
        target_env_id = self.env_id if env_id is None else env_id

        tasks = []
        for idx in range(arr.shape[0]):
            if base_seed is None:
                env_seed = None
                action_seed = None
            elif shared_env_seeds:
                env_seed = int(base_seed)
                action_seed = int(base_seed) * 31 + idx * 17 + 7
            else:
                env_seed = int(base_seed) + idx * max(1, episodes_per_policy)
                action_seed = env_seed
            payload = ("flat_mlp", arr[idx], spec_dict, deterministic, action_temperature)
            tasks.append((target_env_id, payload, episodes_per_policy, env_seed, action_seed, collect_trajectories))

        outputs = (
            self.pool.map(rollout_worker_fn, tasks) if self.pool is not None else [rollout_worker_fn(t) for t in tasks]
        )
        all_trajectories: list[dict] = []
        mean_returns: list[float] = []
        per_policy_returns: list[list[float]] = []
        for trajs, mean_ret, ep_rets in outputs:
            if collect_trajectories:
                all_trajectories.extend(self._convert_trajs(trajs))
            mean_returns.append(mean_ret)
            per_policy_returns.append(ep_rets)
        return all_trajectories, mean_returns, per_policy_returns

    def rollout(
        self,
        policies: Sequence,
        episodes_per_policy: int = 1,
        base_seed: int | None = None,
        collect_trajectories: bool = True,
        env_id: str | None = None,
        shared_env_seeds: bool = False,
    ) -> tuple[list[dict], list[float], list[list[float]]]:
        """Roll out each policy in `policies` and return aligned outputs."""
        target_env_id = self.env_id if env_id is None else env_id
        tasks = []
        for idx, policy in enumerate(policies):
            if base_seed is None:
                env_seed = None
            elif shared_env_seeds:
                env_seed = int(base_seed)
            else:
                env_seed = int(base_seed) + idx * max(1, episodes_per_policy)
            tasks.append((target_env_id, policy, episodes_per_policy, env_seed, env_seed, collect_trajectories))

        outputs = (
            self.pool.map(rollout_worker_fn, tasks) if self.pool is not None else [rollout_worker_fn(t) for t in tasks]
        )

        all_trajectories: list[dict] = []
        mean_returns: list[float] = []
        per_policy_returns: list[list[float]] = []
        for trajs, mean_ret, ep_rets in outputs:
            if collect_trajectories:
                all_trajectories.extend(self._convert_trajs(trajs))
            mean_returns.append(mean_ret)
            per_policy_returns.append(ep_rets)
        return all_trajectories, mean_returns, per_policy_returns

    def shutdown(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()