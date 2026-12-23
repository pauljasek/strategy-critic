import torch


class Policy:
    """Lightweight inference wrapper around PolicyModel (and optional encoder model)."""

    def __init__(self, policy_model, encoder_model=None, deterministic: bool = False):
        self.policy_model = policy_model
        self.encoder_model = encoder_model
        self.deterministic = deterministic

    def __call__(self, obs) -> int:
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
            state = self.encoder_model.encode(obs_tensor) if self.encoder_model is not None else obs_tensor
            action_logits = self.policy_model(state)
            if self.deterministic:
                return int(torch.argmax(action_logits, dim=-1).item())
            categorical_dist = torch.distributions.Categorical(logits=action_logits)
            return int(categorical_dist.sample().item())
