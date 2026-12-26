import multiprocessing
import os
from typing import Sequence
import gymnasium as gym
import numpy as np


_WORKER_ENVS: dict[str, gym.Env] = {}
_WORKER_CNN_MODELS: dict[tuple, object] = {}


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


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
        skip_connections: Sequence[tuple[int, int]] = (),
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
        self.skip_connections = tuple((int(s), int(d)) for s, d in skip_connections)
        self._incoming_skips: dict[int, tuple[int, ...]] = {}
        for s_l, d_l in self.skip_connections:
            self._incoming_skips[d_l] = self._incoming_skips.get(d_l, ()) + (s_l,)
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
        if not self.skip_connections:
            for idx, (w, b) in enumerate(self.layers):
                x = w @ x + b
                if idx < len(self.layers) - 1:
                    x = _np_activation(x, self.activation)
        else:
            h_cache: list[np.ndarray] = [x]
            for idx, (w, b) in enumerate(self.layers):
                x = w @ x + b
                if idx < len(self.layers) - 1:
                    x = _np_activation(x, self.activation)
                    srcs = self._incoming_skips.get(idx + 1)
                    if srcs:
                        for s_l in srcs:
                            x = x + h_cache[s_l]
                h_cache.append(x)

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
            skip_connections=spec_dict.get("skip_connections", ()),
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
                "init_action": np.asarray(steps[0][2], dtype=np.float32),
                "init_rtg": np.array(rtgs[0], dtype=np.float32),
                "policy_idx": np.array(int(cfg.get("policy_idx", -1)) if has_cfg else -1, dtype=np.int64),
                "ep_idx": np.array(ep, dtype=np.int64),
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
        action_noise_stds: Sequence[float] | None = None,
        deterministics: Sequence[bool] | None = None,
        traj_gamma: float = 0.99,
        skip_connections: Sequence[tuple[int, int]] = (),
        per_policy_specs: Sequence[dict] | None = None,
    ) -> tuple[list[dict], list[float], list[list[float]]]:
        """Fast FD-leak-free rollout of canonical flat PolicyModel or CNNPolicyModel parameters.

        When `per_policy_specs` is provided (heterogeneous NAS mode), `flat_params_cpu` may be a list of
        1D tensors/arrays of varying parameter lengths paired 1-to-1 with `per_policy_specs`.
        """
        if isinstance(flat_params_cpu, (list, tuple)):
            param_list = [
                np.asarray(p.detach().cpu().numpy() if hasattr(p, "detach") else p, dtype=np.float32).reshape(-1)
                for p in flat_params_cpu
            ]
        else:
            arr = np.asarray(
                flat_params_cpu.detach().cpu().numpy() if hasattr(flat_params_cpu, "detach") else flat_params_cpu,
                dtype=np.float32,
            )
            if arr.ndim == 1:
                arr = arr[None, :]
            param_list = [arr[i] for i in range(arr.shape[0])]
        n_pols = len(param_list)
        base_cfg = {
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
            "traj_gamma": float(traj_gamma),
        }
        target_env_id = self.env_id if env_id is None else env_id

        tasks = []
        for idx in range(n_pols):
            if base_seed is None:
                env_seed = None
                action_seed = None
            elif shared_env_seeds:
                env_seed = int(base_seed)
                action_seed = int(base_seed) * 31 + idx * 17 + 7
            else:
                env_seed = int(base_seed) + idx * max(1, episodes_per_policy)
                action_seed = env_seed

            if action_noise_stds is not None or deterministics is not None:
                cfg = dict(base_cfg)
                if action_noise_stds is not None:
                    cfg["action_noise_std"] = float(action_noise_stds[idx])
                if deterministics is not None:
                    cfg["deterministic"] = bool(deterministics[idx])
            else:
                cfg = base_cfg

            if cnn_kwargs is not None:
                payload = ("flat_cnn", param_list[idx], cnn_kwargs, cfg)
            elif per_policy_specs is not None:
                sd = per_policy_specs[idx]
                spec_dict = {
                    "layer_dims": tuple(int(d) for d in sd["layer_dims"]),
                    "activation": str(sd.get("activation", activation)),
                    "skip_connections": tuple((int(s), int(d)) for s, d in sd.get("skip_connections", ())),
                }
                payload = ("flat_mlp", param_list[idx], spec_dict, cfg)
            else:
                assert layer_dims is not None
                spec_dict = {
                    "layer_dims": tuple(int(d) for d in layer_dims),
                    "activation": activation,
                    "skip_connections": tuple((int(s), int(d)) for s, d in skip_connections),
                }
                payload = ("flat_mlp", param_list[idx], spec_dict, cfg)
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

    def rollout_switched(
        self,
        pool_params_cpu,
        layer_dims: Sequence[int],
        activation: str = "tanh",
        num_episodes: int = 4,
        switch_mode: str = "explore",
        switch_interval: int = 48,
        switch_min_len: int | None = None,
        switch_max_len: int | None = None,
        switch_max_count: int = 40,
        carrier_count: int = 0,
        probe_prob: float = 0.65,
        init_policy_indices: Sequence[int] | None = None,
        critic=None,
        critic_device=None,
        lcb_beta: float = 0.0,
        base_seed: int | None = None,
        env_id: str | None = None,
        deterministic: bool = True,
        action_type: str = "discrete",
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        action_temperature: float = 1.0,
        action_noise_std: float = 0.0,
        obs_mean: np.ndarray | None = None,
        obs_std: np.ndarray | None = None,
        traj_gamma: float = 0.99,
        skip_connections: Sequence[tuple[int, int]] = (),
        pool_spec=None,
        pool_specs=None,
    ) -> tuple[list[dict], list[float]]:
        """R21: Mid-episode policy switching ('explore', 'gpi', or 'multi_probe' random-timestep off-policy probing).

        In 'multi_probe' mode, switches happen at random timesteps (segment lengths drawn uniformly from
        [switch_min_len, switch_max_len], up to switch_max_count switches/episode) across a large pool of
        carriers + off-policy probe policies so a single episode tests dozens of policies across mid-episode states.
        Supports heterogeneous NAS topologies when `pool_specs` is provided.

        Returns:
            (trajectories with step_policy_idx & switch_steps, composite_episode_returns)
        """
        import torch

        is_hetero_pool = pool_specs is not None
        if is_hetero_pool:
            arr_list = [
                np.asarray(p.detach().cpu().numpy() if hasattr(p, "detach") else p, dtype=np.float32).reshape(-1)
                for p in pool_params_cpu
            ]
            n_pool = len(arr_list)
            arr = None
        else:
            arr = np.asarray(
                pool_params_cpu.detach().cpu().numpy() if hasattr(pool_params_cpu, "detach") else pool_params_cpu,
                dtype=np.float32,
            )
            if arr.ndim == 1:
                arr = arr[None, :]
            n_pool = int(arr.shape[0])
            arr_list = None
        if n_pool < 2 or num_episodes <= 0:
            return [], []

        target_env_id = self.env_id if env_id is None else env_id
        env = _get_worker_env(target_env_id)
        interval = max(4, int(switch_interval))
        min_len = max(3, int(switch_min_len)) if switch_min_len is not None else (8 if switch_mode == "multi_probe" else max(4, interval // 2))
        max_len = max(min_len + 1, int(switch_max_len)) if switch_max_len is not None else (32 if switch_mode == "multi_probe" else interval + max(4, interval // 2))
        max_sw = max(1, int(switch_max_count))
        n_carriers = int(np.clip(carrier_count, 0, n_pool)) if carrier_count > 0 else min(n_pool, 6)

        om = None if obs_mean is None else np.asarray(obs_mean, dtype=np.float32).reshape(-1)
        os_ = None if obs_std is None else np.maximum(np.asarray(obs_std, dtype=np.float32).reshape(-1), 1e-2)

        has_critic = (critic is not None) and getattr(critic, "has_state_critic", False)
        use_gpi_global = (switch_mode == "gpi") and has_critic
        use_multi = (switch_mode == "multi_probe")
        need_critic_cache = use_gpi_global or (use_multi and has_critic and n_carriers >= 2)

        # Pre-encode policy graph readouts ONCE so GPI scoring at any switch point only runs StateActionQHead (<0.3ms)!
        gpi_n = n_pool if use_gpi_global else n_carriers
        pool_t = None
        pool_t_list = None
        gpi_specs = None
        cached_ro = None
        was_training = critic.training if need_critic_cache else False
        if need_critic_cache:
            critic.eval()
            with torch.no_grad():
                if is_hetero_pool:
                    assert arr_list is not None and pool_specs is not None
                    gpi_specs = list(pool_specs[:gpi_n])
                    pool_t_list = [torch.from_numpy(arr_list[i]).to(critic_device) for i in range(gpi_n)]
                    cached_ro = critic.encode_policy_readouts_hetero(gpi_specs, pool_t_list)
                else:
                    assert arr is not None
                    pool_t = torch.from_numpy(arr[:gpi_n]).to(critic_device)
                    cached_ro = critic.encode_policy_readouts(pool_t, spec=pool_spec)

        # Round-robin permutation of off-policy probe indices across episodes so every pool policy gets tested
        global_rng = np.random.default_rng(None if base_seed is None else int(base_seed) + 7919)
        probe_ids = list(range(n_carriers, n_pool)) if (use_multi and n_pool > n_carriers) else list(range(n_pool))
        probe_queue: list[int] = []

        def _next_probe(cur_p: int) -> int:
            nonlocal probe_queue
            if not probe_queue:
                probe_queue = list(probe_ids)
                global_rng.shuffle(probe_queue)
            for idx_q in range(len(probe_queue)):
                if probe_queue[idx_q] != cur_p:
                    return probe_queue.pop(idx_q)
            return probe_queue.pop(0)

        trajectories: list[dict] = []
        ep_returns: list[float] = []
        try:
            for ep in range(num_episodes):
                ep_seed = None if base_seed is None else int(base_seed) + ep * 13 + 5
                rng = np.random.default_rng(None if ep_seed is None else ep_seed * 31 + 11)
                if is_hetero_pool:
                    assert arr_list is not None and pool_specs is not None
                    policies = [
                        _NumpyMLPPolicy(
                            flat_params=arr_list[i],
                            layer_dims=tuple(int(d) for d in pool_specs[i].layer_dims),
                            activation=pool_specs[i].activation,
                            deterministic=deterministic,
                            rng=rng,
                            action_type=action_type,
                            action_low=action_low,
                            action_high=action_high,
                            action_temperature=action_temperature,
                            action_noise_std=action_noise_std,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            skip_connections=pool_specs[i].skip_connections,
                        )
                        for i in range(n_pool)
                    ]
                else:
                    assert arr is not None
                    policies = [
                        _NumpyMLPPolicy(
                            flat_params=arr[i],
                            layer_dims=tuple(int(d) for d in layer_dims),
                            activation=activation,
                            deterministic=deterministic,
                            rng=rng,
                            action_type=action_type,
                            action_low=action_low,
                            action_high=action_high,
                            action_temperature=action_temperature,
                            action_noise_std=action_noise_std,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            skip_connections=skip_connections,
                        )
                        for i in range(n_pool)
                    ]
                obs, _ = env.reset(seed=ep_seed)
                # In multi_probe: ~1/3 episodes run random-timestep GPI over carriers (good for stitched elites/distill),
                # ~2/3 episodes run high-frequency random-timestep off-policy multi-policy probing!
                ep_is_gpi = use_gpi_global or (use_multi and has_critic and n_carriers >= 2 and (ep % 3 == 0))

                if init_policy_indices:
                    cur_pid = int(init_policy_indices[ep % len(init_policy_indices)]) % n_pool
                elif use_multi and n_carriers > 0:
                    # Start with a competent carrier policy to enter rich mid-episode states!
                    cur_pid = int(ep % n_carriers)
                else:
                    cur_pid = 0

                if ep_is_gpi and (not use_multi):
                    next_sw = interval
                else:
                    next_sw = int(rng.integers(min_len, max_len + 1))
                switches_done = 0
                ep_max_sw = max_sw if (use_multi or switch_min_len is not None) else 2

                obs_l, nobs_l, act_l, rew_l, term_l, trunc_l, pid_l = [], [], [], [], [], [], []
                switch_steps: list[int] = []
                total_r = 0.0
                t = 0
                while True:
                    if ep_is_gpi and (t == 0 or t == next_sw):
                        x_norm = np.asarray(obs, dtype=np.float32).reshape(-1)
                        if om is not None and os_ is not None:
                            x_norm = np.clip((x_norm - om) / os_, -5.0, 5.0)
                        s_t = torch.from_numpy(x_norm).to(device=critic_device, dtype=torch.float32).unsqueeze(0)
                        with torch.no_grad():
                            # Half LCB (exploitation), half UCB (exploration) across GPI episodes
                            beta_ep = lcb_beta if ((ep // (3 if use_multi else 1)) % 2 == 0) else -abs(lcb_beta)
                            if is_hetero_pool:
                                vm, vs, _ = critic.forward_state_v_lcb_from_readout_hetero(
                                    readouts=cached_ro,
                                    specs=gpi_specs,
                                    flat_params_list=pool_t_list,
                                    norm_obs=s_t,
                                    lcb_beta=0.0,
                                    target=False,
                                )
                            else:
                                vm, vs, _ = critic.forward_state_v_lcb_from_readout(
                                    readouts=cached_ro,
                                    flat_params=pool_t,
                                    norm_obs=s_t,
                                    lcb_beta=0.0,
                                    target=False,
                                    spec=pool_spec,
                                )
                            score = (vm - beta_ep * vs).squeeze(-1)
                            new_pid = int(torch.argmax(score).item())
                        if t > 0 and new_pid != cur_pid:
                            switch_steps.append(t)
                            switches_done += 1
                        cur_pid = new_pid
                        if t > 0:
                            next_sw = (t + int(rng.integers(min_len, max_len + 1))) if use_multi else (t + interval)
                    elif (not ep_is_gpi) and t == next_sw and switches_done < ep_max_sw:
                        if use_multi:
                            # Interleave off-policy probes (prob=probe_prob) with known carriers (1-probe_prob)
                            # so each episode stays alive longer AND creates sharp low-uncertainty telescoping anchors!
                            if float(rng.random()) < probe_prob or n_carriers < 2:
                                new_pid = _next_probe(cur_pid)
                            else:
                                c_choices = [j for j in range(n_carriers) if j != cur_pid]
                                new_pid = int(c_choices[int(rng.integers(0, len(c_choices)))])
                        else:
                            choices = [j for j in range(n_pool) if j != cur_pid]
                            new_pid = int(choices[int(rng.integers(0, len(choices)))])
                        if new_pid != cur_pid:
                            cur_pid = new_pid
                            switch_steps.append(t)
                            switches_done += 1
                        next_sw = t + int(rng.integers(min_len, max_len + 1))

                    action = policies[cur_pid](obs)
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    obs_l.append(obs)
                    nobs_l.append(next_obs)
                    act_l.append(action)
                    rew_l.append(float(reward))
                    term_l.append(float(terminated))
                    trunc_l.append(float(truncated))
                    pid_l.append(cur_pid)
                    total_r += float(reward)
                    obs = next_obs
                    t += 1
                    if terminated or truncated:
                        break

                n_full = len(rew_l)
                rtgs = np.zeros(n_full, dtype=np.float32)
                acc = 0.0
                for k in range(n_full - 1, -1, -1):
                    acc = rew_l[k] + (0.0 if term_l[k] > 0.5 else traj_gamma * acc)
                    rtgs[k] = acc

                traj = {
                    "obs": torch.from_numpy(np.array(obs_l, dtype=np.float32)),
                    "next_obs": torch.from_numpy(np.array(nobs_l, dtype=np.float32)),
                    "action": torch.from_numpy(np.array(act_l, dtype=np.float32)),
                    "reward": torch.from_numpy(np.array(rew_l, dtype=np.float32)),
                    "terminated": torch.from_numpy(np.array(term_l, dtype=np.float32)),
                    "truncated": torch.from_numpy(np.array(trunc_l, dtype=np.float32)),
                    "rtg": torch.from_numpy(rtgs),
                    "init_obs": torch.from_numpy(np.asarray(obs_l[0], dtype=np.float32)),
                    "step_policy_idx": torch.from_numpy(np.array(pid_l, dtype=np.int64)),
                    "switch_steps": torch.from_numpy(np.array(switch_steps, dtype=np.int64)),
                    "switched": torch.tensor(1, dtype=torch.int64),
                    "ep_return": torch.tensor(total_r, dtype=torch.float32),
                }
                trajectories.append(traj)
                ep_returns.append(float(total_r))
        finally:
            if need_critic_cache:
                critic.train(was_training)

        return trajectories, ep_returns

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