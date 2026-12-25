import multiprocessing
from typing import Sequence
import gymnasium as gym
import numpy as np


_WORKER_ENVS: dict[str, gym.Env] = {}
_WORKER_CNN_MODELS: dict[tuple, object] = {}


def _init_worker():
    pass


def _preprocess_image_obs(obs: np.ndarray, downsample: int = 2) -> np.ndarray:
    """Fast pure-NumPy HWC uint8 -> CHW float32 [-1, 1] preprocessing with optional block-average downsampling."""
    arr = np.asarray(obs, dtype=np.float32)
    if downsample > 1 and arr.ndim == 3 and (arr.shape[0] % downsample == 0) and (arr.shape[1] % downsample == 0):
        h, w, c = arr.shape
        arr = arr.reshape(h // downsample, downsample, w // downsample, downsample, c).mean(axis=(1, 3))
    if arr.ndim == 3:
        arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return (arr / 127.5 - 1.0).astype(np.float32)


class _CarRacingWrapper(gym.Wrapper):
    """Standard fast RL wrapper for CarRacing-v3: 48x48 CHW float32, frame_skip=4, off-track patience."""

    def __init__(self, env: gym.Env, frame_skip: int = 4, downsample: int = 2, neg_patience: int = 25):
        super().__init__(env)
        self.frame_skip = int(frame_skip)
        self.downsample = int(downsample)
        self.neg_patience = int(neg_patience)
        self._neg_steps = 0
        self._macro_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._neg_steps = 0
        self._macro_steps = 0
        return _preprocess_image_obs(obs, self.downsample), info

    def step(self, action):
        total_r = 0.0
        terminated = False
        truncated = False
        info = {}
        obs = None
        for _ in range(self.frame_skip):
            obs, r, term, trunc, info = self.env.step(action)
            total_r += float(r)
            if term or trunc:
                terminated = bool(term)
                truncated = bool(trunc)
                break
        self._macro_steps += 1
        if self._macro_steps > 14:
            if total_r < 0.0:
                self._neg_steps += 1
            else:
                self._neg_steps = 0
            if self.neg_patience > 0 and self._neg_steps >= self.neg_patience:
                truncated = True
        return _preprocess_image_obs(obs, self.downsample), total_r, terminated, truncated, info


def _make_env(env_id: str) -> gym.Env:
    if env_id == "CarRacing-v3-Discrete":
        base = gym.make("CarRacing-v3", continuous=False)
        return _CarRacingWrapper(base, frame_skip=4, downsample=2, neg_patience=25)
    if env_id == "CarRacing-v3":
        base = gym.make("CarRacing-v3", continuous=True)
        return _CarRacingWrapper(base, frame_skip=4, downsample=2, neg_patience=25)
    return gym.make(env_id)


def _get_worker_env(env_id: str) -> gym.Env:
    env = _WORKER_ENVS.get(env_id)
    if env is None:
        env = _make_env(env_id)
        _WORKER_ENVS[env_id] = env
    return env


def inspect_env(env_id: str) -> dict:
    """Inspect a Gymnasium environment's observation (vector or image) and action space metadata."""
    env = _make_env(env_id)
    try:
        obs_shape = tuple(int(s) for s in env.observation_space.shape)
        if len(obs_shape) == 3:
            obs_type = "image"
            # Raw CarRacing obs space is (96, 96, 3) HWC -> wrapped to (3, 48, 48) CHW
            in_channels = int(obs_shape[2]) if obs_shape[2] <= 16 else int(obs_shape[0])
            obs_dim = in_channels
        else:
            obs_type = "vector"
            in_channels = None
            obs_dim = int(np.prod(obs_shape))

        if isinstance(env.action_space, gym.spaces.Discrete):
            return {
                "env_id": env_id,
                "obs_type": obs_type,
                "obs_shape": obs_shape,
                "obs_dim": obs_dim,
                "in_channels": in_channels,
                "action_type": "discrete",
                "action_dim": int(env.action_space.n),
                "action_low": None,
                "action_high": None,
            }
        if isinstance(env.action_space, gym.spaces.Box):
            return {
                "env_id": env_id,
                "obs_type": obs_type,
                "obs_shape": obs_shape,
                "obs_dim": obs_dim,
                "in_channels": in_channels,
                "action_type": "continuous",
                "action_dim": int(np.prod(env.action_space.shape)),
                "action_low": env.action_space.low.astype(np.float32).reshape(-1),
                "action_high": env.action_space.high.astype(np.float32).reshape(-1),
            }
        raise ValueError(f"Unsupported action space for {env_id}: {env.action_space}")
    finally:
        env.close()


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
    """Zero-overhead NumPy MLP policy runner supporting Discrete and continuous Box action spaces."""

    def __init__(
        self,
        flat_params: np.ndarray,
        layer_dims: tuple[int, ...],
        activation: str,
        deterministic: bool,
        rng: np.random.Generator,
        action_type: str = "discrete",
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        action_temperature: float = 1.0,
        action_noise_std: float = 0.0,
        obs_mean: np.ndarray | None = None,
        obs_std: np.ndarray | None = None,
    ):
        self.activation = activation
        self.deterministic = deterministic
        self.rng = rng
        self.action_type = action_type
        self.action_low = action_low
        self.action_high = action_high
        self.action_temperature = max(float(action_temperature), 1e-4)
        self.action_noise_std = float(action_noise_std)
        self.obs_mean = None if obs_mean is None else np.asarray(obs_mean, dtype=np.float32).reshape(-1)
        self.obs_std = None if obs_std is None else np.maximum(np.asarray(obs_std, dtype=np.float32).reshape(-1), 1e-2)
        if action_low is not None and action_high is not None:
            self.action_scale = 0.5 * (action_high - action_low)
            self.action_bias = 0.5 * (action_high + action_low)
        else:
            self.action_scale = None
            self.action_bias = None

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

    def __call__(self, obs: np.ndarray):
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if self.obs_mean is not None and self.obs_std is not None:
            x = np.clip((x - self.obs_mean) / self.obs_std, -5.0, 5.0)
        for idx, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if idx < len(self.layers) - 1:
                x = _np_activation(x, self.activation)

        if self.action_type == "continuous":
            u = np.tanh(x).astype(np.float32)
            if (not self.deterministic) and self.action_noise_std > 0.0:
                u = np.clip(u + self.rng.normal(0.0, self.action_noise_std, size=u.shape).astype(np.float32), -1.0, 1.0)
            if self.action_scale is not None:
                return np.clip(self.action_bias + self.action_scale * u, self.action_low, self.action_high).astype(
                    np.float32
                )
            return u

        if self.deterministic:
            return int(np.argmax(x))
        scaled = x / self.action_temperature
        x_shift = scaled - np.max(scaled)
        probs = np.exp(x_shift)
        probs /= np.sum(probs)
        return int(self.rng.choice(len(probs), p=probs))


class _WorkerCNNPolicy:
    """Cached single-thread PyTorch CNN runner fed purely via NumPy flat_params (zero IPC FD sharing)."""

    def __init__(self, flat_params: np.ndarray, cnn_kwargs: dict, cfg: dict, rng: np.random.Generator):
        import torch
        from policy_model import CNNPolicyModel

        key = (
            cnn_kwargs["in_channels"],
            tuple(tuple(c) for c in cnn_kwargs["conv_specs"]),
            tuple(cnn_kwargs["pool_grid"]),
            tuple(cnn_kwargs["mlp_hidden_dims"]),
            cnn_kwargs["action_dim"],
            cnn_kwargs["activation"],
        )
        model = _WORKER_CNN_MODELS.get(key)
        if model is None:
            torch.set_num_threads(1)
            model = CNNPolicyModel(**cnn_kwargs, orthogonal_init=False)
            model.eval()
            _WORKER_CNN_MODELS[key] = model

        model.load_flat_parameters(torch.from_numpy(np.ascontiguousarray(flat_params, dtype=np.float32)))
        self.torch = torch
        self.model = model
        self.rng = rng
        self.deterministic = bool(cfg["deterministic"])
        self.action_type = cfg["action_type"]
        self.action_low = cfg["action_low"]
        self.action_high = cfg["action_high"]
        self.action_temperature = max(float(cfg["action_temperature"]), 1e-4)
        self.action_noise_std = float(cfg["action_noise_std"])
        if self.action_low is not None and self.action_high is not None:
            self.action_scale = 0.5 * (self.action_high - self.action_low)
            self.action_bias = 0.5 * (self.action_high + self.action_low)
        else:
            self.action_scale = None
            self.action_bias = None

    def __call__(self, obs: np.ndarray):
        with self.torch.no_grad():
            t = self.torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32))
            raw = self.model(t).numpy()

        if self.action_type == "continuous":
            u = np.tanh(raw).astype(np.float32)
            if (not self.deterministic) and self.action_noise_std > 0.0:
                u = np.clip(u + self.rng.normal(0.0, self.action_noise_std, size=u.shape).astype(np.float32), -1.0, 1.0)
            if self.action_scale is not None:
                return np.clip(self.action_bias + self.action_scale * u, self.action_low, self.action_high).astype(
                    np.float32
                )
            return u

        if self.deterministic:
            return int(np.argmax(raw))
        scaled = raw / self.action_temperature
        x_shift = scaled - np.max(scaled)
        probs = np.exp(x_shift)
        probs /= np.sum(probs)
        return int(self.rng.choice(len(probs), p=probs))


def rollout_worker_fn(args):
    env_id, payload, episodes, env_seed, action_seed, collect_trajectories = args
    env = _get_worker_env(env_id)

    if isinstance(payload, tuple) and len(payload) == 4 and payload[0] == "flat_mlp":
        _, flat_params, spec_dict, cfg = payload
        rng = np.random.default_rng(action_seed)
        policy = _NumpyMLPPolicy(
            flat_params=flat_params,
            layer_dims=tuple(spec_dict["layer_dims"]),
            activation=spec_dict["activation"],
            deterministic=bool(cfg["deterministic"]),
            rng=rng,
            action_type=cfg["action_type"],
            action_low=cfg["action_low"],
            action_high=cfg["action_high"],
            action_temperature=float(cfg["action_temperature"]),
            action_noise_std=float(cfg["action_noise_std"]),
            obs_mean=cfg.get("obs_mean"),
            obs_std=cfg.get("obs_std"),
        )
    elif isinstance(payload, tuple) and len(payload) == 4 and payload[0] == "flat_cnn":
        _, flat_params, cnn_kwargs, cfg = payload
        rng = np.random.default_rng(action_seed)
        policy = _WorkerCNNPolicy(flat_params=flat_params, cnn_kwargs=cnn_kwargs, cfg=cfg, rng=rng)
    else:
        policy = payload

    trajectories = []
    returns = []
    ep_lens = []
    bdescs = []
    has_cfg = isinstance(payload, tuple) and len(payload) == 4
    collect_bdesc = bool(cfg.get("collect_behavior_desc", False)) if has_cfg else False
    collect_obs_stats = bool(cfg.get("collect_obs_stats", False)) if has_cfg else False
    b_obs_mean = cfg.get("obs_mean") if has_cfg else None
    b_obs_std = cfg.get("obs_std") if has_cfg else None
    if b_obs_mean is not None and b_obs_std is not None:
        b_obs_mean = np.asarray(b_obs_mean, dtype=np.float32).reshape(-1)
        b_obs_std = np.maximum(np.asarray(b_obs_std, dtype=np.float32).reshape(-1), 1e-2)
    obs_stat_count = 0
    obs_stat_sum: np.ndarray | None = None
    obs_stat_sq: np.ndarray | None = None

    for ep in range(episodes):
        ep_seed = None if env_seed is None else int(env_seed) + ep
        obs, info = env.reset(seed=ep_seed)
        steps = [] if collect_trajectories else None
        total_return = 0.0
        n_steps = 0

        is_vec_obs = isinstance(obs, np.ndarray) and obs.ndim == 1
        if collect_obs_stats and is_vec_obs:
            x0_64 = np.asarray(obs, dtype=np.float64).reshape(-1)
            if obs_stat_sum is None:
                obs_stat_sum = np.zeros_like(x0_64, dtype=np.float64)
                obs_stat_sq = np.zeros_like(x0_64, dtype=np.float64)
            obs_stat_sum += x0_64
            obs_stat_sq += x0_64 * x0_64
            obs_stat_count += 1

        track_b = collect_bdesc and is_vec_obs
        if track_b:
            x0 = np.asarray(obs, dtype=np.float32).reshape(-1)
            if b_obs_mean is not None and b_obs_std is not None:
                x0 = np.clip((x0 - b_obs_mean) / b_obs_std, -5.0, 5.0)
            o_min = x0.copy()
            o_max = x0.copy()
            o_last = x0

        while True:
            action = policy(obs) if policy is not None else env.action_space.sample()
            next_obs, reward, terminated, truncated, info = env.step(action)
            total_return += float(reward)
            n_steps += 1

            if collect_obs_stats and is_vec_obs and (not (terminated or truncated)):
                xn_64 = np.asarray(next_obs, dtype=np.float64).reshape(-1)
                obs_stat_sum += xn_64
                obs_stat_sq += xn_64 * xn_64
                obs_stat_count += 1

            if track_b:
                xn = np.asarray(next_obs, dtype=np.float32).reshape(-1)
                if b_obs_mean is not None and b_obs_std is not None:
                    xn = np.clip((xn - b_obs_mean) / b_obs_std, -5.0, 5.0)
                np.minimum(o_min, xn, out=o_min)
                np.maximum(o_max, xn, out=o_max)
                o_last = xn

            if collect_trajectories:
                steps.append((obs, next_obs, action, reward, terminated, truncated))

            obs = next_obs
            if terminated or truncated:
                break

        returns.append(total_return)
        ep_lens.append(float(n_steps))
        if track_b:
            bdescs.append(np.concatenate([o_min, o_max, o_last], axis=0).astype(np.float32))
        if collect_trajectories:
            # Compute exact discounted return-to-go over the FULL un-truncated episode before windowing.
            gamma_rtg = float(cfg.get("traj_gamma", 0.99)) if has_cfg else 0.99
            n_full = len(steps)
            rtgs = np.zeros(n_full, dtype=np.float32)
            running_g = 0.0
            for t_idx in range(n_full - 1, -1, -1):
                r_t = float(steps[t_idx][3])
                term_t = bool(steps[t_idx][4])
                running_g = r_t + (0.0 if term_t else gamma_rtg * running_g)
                rtgs[t_idx] = running_g

            # Keep a CONTIGUOUS window (never strided) so Dreamer RSSM trains on unbroken temporal sequences.
            traj_cap = int(cfg.get("traj_max_steps_per_ep") or 0) if has_cfg else 0
            if traj_cap > 0 and n_full > traj_cap:
                if has_cfg and "rng" in locals():
                    start_w = int(rng.integers(0, n_full - traj_cap + 1))
                else:
                    start_w = 0
                end_w = start_w + traj_cap
                steps_out = steps[start_w:end_w]
                rtgs_out = rtgs[start_w:end_w]
            else:
                steps_out = steps
                rtgs_out = rtgs
            traj = {
                "obs": np.array([d[0] for d in steps_out], dtype=np.float32),
                "next_obs": np.array([d[1] for d in steps_out], dtype=np.float32),
                "action": np.array([d[2] for d in steps_out], dtype=np.float32),
                "reward": np.array([d[3] for d in steps_out], dtype=np.float32),
                "terminated": np.array([d[4] for d in steps_out], dtype=np.float32),
                "truncated": np.array([d[5] for d in steps_out], dtype=np.float32),
                "rtg": rtgs_out.astype(np.float32),
                "init_obs": np.asarray(steps[0][0], dtype=np.float32),
                "policy_idx": np.array(int(cfg.get("policy_idx", -1)) if has_cfg else -1, dtype=np.int64),
            }
            trajectories.append(traj)

    mean_bdesc = np.mean(bdescs, axis=0).astype(np.float32) if bdescs else None
    obs_stats = (obs_stat_count, obs_stat_sum, obs_stat_sq) if (obs_stat_count > 0 and obs_stat_sum is not None) else None
    return trajectories, float(np.mean(returns)), returns, mean_bdesc, float(np.mean(ep_lens)), obs_stats


class RolloutManager:
    """Evaluates distinct MLP or CNN policies across a reusable worker pool with zero PyTorch FD sharing."""

    def __init__(self, num_rollout_workers: int = 4, env_id: str = "CartPole-v1"):
        self.num_rollout_workers = max(1, int(num_rollout_workers))
        self.env_id = env_id
        self.pool = None
        self.last_behavior_descs: np.ndarray | None = None
        self.last_ep_lengths: np.ndarray | None = None
        self.last_obs_stats: tuple[int, np.ndarray, np.ndarray] | None = None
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
        layer_dims: Sequence[int] | None = None,
        activation: str = "tanh",
        deterministic: bool = False,
        episodes_per_policy: int = 1,
        base_seed: int | None = None,
        collect_trajectories: bool = False,
        env_id: str | None = None,
        shared_env_seeds: bool = False,
        action_type: str = "discrete",
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        action_temperature: float = 1.0,
        action_noise_std: float = 0.0,
        cnn_kwargs: dict | None = None,
        obs_mean: np.ndarray | None = None,
        obs_std: np.ndarray | None = None,
        collect_behavior_desc: bool = False,
        collect_obs_stats: bool = False,
        traj_max_steps_per_ep: int | None = None,
    ) -> tuple[list[dict], list[float], list[list[float]]]:
        """Fast FD-leak-free rollout of canonical flat PolicyModel or CNNPolicyModel parameters."""
        arr = np.asarray(
            flat_params_cpu.detach().cpu().numpy() if hasattr(flat_params_cpu, "detach") else flat_params_cpu,
            dtype=np.float32,
        )
        if arr.ndim == 1:
            arr = arr[None, :]
        cfg = {
            "deterministic": deterministic,
            "action_type": action_type,
            "action_low": action_low,
            "action_high": action_high,
            "action_temperature": action_temperature,
            "action_noise_std": action_noise_std,
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "collect_behavior_desc": bool(collect_behavior_desc),
            "collect_obs_stats": bool(collect_obs_stats),
            "traj_max_steps_per_ep": traj_max_steps_per_ep,
        }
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

            if cnn_kwargs is not None:
                payload = ("flat_cnn", arr[idx], cnn_kwargs, cfg)
            else:
                assert layer_dims is not None
                spec_dict = {"layer_dims": tuple(int(d) for d in layer_dims), "activation": activation}
                payload = ("flat_mlp", arr[idx], spec_dict, cfg)
            tasks.append((target_env_id, payload, episodes_per_policy, env_seed, action_seed, collect_trajectories))

        outputs = (
            self.pool.map(rollout_worker_fn, tasks) if self.pool is not None else [rollout_worker_fn(t) for t in tasks]
        )
        all_trajectories: list[dict] = []
        mean_returns: list[float] = []
        per_policy_returns: list[list[float]] = []
        all_bdescs: list[np.ndarray] = []
        all_lens: list[float] = []
        total_obs_count = 0
        total_obs_sum: np.ndarray | None = None
        total_obs_sq: np.ndarray | None = None
        for p_idx, (trajs, mean_ret, ep_rets, bdesc, mean_len, obs_stats) in enumerate(outputs):
            if collect_trajectories:
                for t in trajs:
                    t["policy_idx"] = np.array(p_idx, dtype=np.int64)
                all_trajectories.extend(self._convert_trajs(trajs))
            mean_returns.append(mean_ret)
            per_policy_returns.append(ep_rets)
            all_lens.append(mean_len)
            if bdesc is not None:
                all_bdescs.append(bdesc)
            if obs_stats is not None:
                c, s, sq = obs_stats
                total_obs_count += int(c)
                if total_obs_sum is None:
                    total_obs_sum = s.copy()
                    total_obs_sq = sq.copy()
                else:
                    total_obs_sum += s
                    total_obs_sq += sq
        self.last_behavior_descs = (
            np.stack(all_bdescs, axis=0) if len(all_bdescs) == len(outputs) and len(all_bdescs) > 0 else None
        )
        self.last_ep_lengths = np.asarray(all_lens, dtype=np.float32) if all_lens else None
        self.last_obs_stats = (
            (total_obs_count, total_obs_sum, total_obs_sq)
            if (total_obs_count > 0 and total_obs_sum is not None)
            else None
        )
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
        all_lens: list[float] = []
        for trajs, mean_ret, ep_rets, _, mean_len, _ in outputs:
            if collect_trajectories:
                all_trajectories.extend(self._convert_trajs(trajs))
            mean_returns.append(mean_ret)
            per_policy_returns.append(ep_rets)
            all_lens.append(mean_len)
        self.last_behavior_descs = None
        self.last_ep_lengths = np.asarray(all_lens, dtype=np.float32) if all_lens else None
        self.last_obs_stats = None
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