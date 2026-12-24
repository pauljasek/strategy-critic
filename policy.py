import numpy as np
import torch


class Policy:
    """Inference wrapper around PolicyModel or CNNPolicyModel supporting Discrete and Box action spaces."""

    def __init__(
        self,
        policy_model,
        encoder_model=None,
        deterministic: bool = False,
        action_type: str = "discrete",
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        action_noise_std: float = 0.0,
        obs_type: str = "vector",
    ):
        self.policy_model = policy_model
        self.encoder_model = encoder_model
        self.deterministic = deterministic
        self.action_type = action_type
        self.obs_type = obs_type
        self.action_low = None if action_low is None else np.asarray(action_low, dtype=np.float32)
        self.action_high = None if action_high is None else np.asarray(action_high, dtype=np.float32)
        self.action_noise_std = float(action_noise_std)

    def __call__(self, obs):
        with torch.no_grad():
            arr = np.asarray(obs, dtype=np.float32)
            if self.obs_type == "image":
                obs_tensor = torch.as_tensor(arr, dtype=torch.float32)
                raw_out = self.policy_model(obs_tensor)
            else:
                obs_tensor = torch.as_tensor(arr.reshape(-1), dtype=torch.float32)
                state = self.encoder_model.encode(obs_tensor) if self.encoder_model is not None else obs_tensor
                raw_out = self.policy_model(state)

            if self.action_type == "continuous":
                u = torch.tanh(raw_out).cpu().numpy().astype(np.float32)
                if (not self.deterministic) and self.action_noise_std > 0.0:
                    u = np.clip(
                        u + np.random.normal(0.0, self.action_noise_std, size=u.shape).astype(np.float32), -1.0, 1.0
                    )
                if self.action_low is not None and self.action_high is not None:
                    scale = 0.5 * (self.action_high - self.action_low)
                    bias = 0.5 * (self.action_high + self.action_low)
                    return np.clip(bias + scale * u, self.action_low, self.action_high).astype(np.float32)
                return u

            if self.deterministic:
                return int(torch.argmax(raw_out, dim=-1).item())
            categorical_dist = torch.distributions.Categorical(logits=raw_out)
            return int(categorical_dist.sample().item())
