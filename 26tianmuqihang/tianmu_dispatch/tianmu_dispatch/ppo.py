from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    optim = None


@dataclass
class PPOConfig:
    gamma: float = 0.98
    gae_lambda: float = 0.95
    lr: float = 3e-4
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    update_epochs: int = 4


class ActorCritic(nn.Module if nn is not None else object):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.policy = nn.Linear(hidden, action_dim)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs):
        h = self.shared(obs)
        return self.policy(h), self.value(h).squeeze(-1)


class PPOAgent:
    def __init__(self, obs_dim: int, action_dim: int, cfg: PPOConfig | None = None, seed: int = 0) -> None:
        if torch is None:
            raise ImportError("PPOAgent requires PyTorch. Install it with: pip install torch")
        self.cfg = cfg or PPOConfig()
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim, action_dim)
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.cfg.lr)

    def act(self, state: np.ndarray, mask: np.ndarray, greedy: bool = False) -> tuple[int, float, float]:
        obs = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.net(obs)
            logits = logits.masked_fill(mask_t <= 0, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            action = torch.argmax(logits, dim=-1) if greedy else dist.sample()
            logp = dist.log_prob(action)
        return int(action.item()), float(logp.item()), float(value.item())

    def update(self, rollout: dict[str, np.ndarray]) -> dict[str, float]:
        obs = torch.as_tensor(rollout["obs"], dtype=torch.float32)
        actions = torch.as_tensor(rollout["actions"], dtype=torch.long)
        old_logp = torch.as_tensor(rollout["logp"], dtype=torch.float32)
        returns = torch.as_tensor(rollout["returns"], dtype=torch.float32)
        adv = torch.as_tensor(rollout["advantages"], dtype=torch.float32)
        masks = torch.as_tensor(rollout["masks"], dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        last_loss = 0.0
        for _ in range(self.cfg.update_epochs):
            logits, value = self.net(obs)
            logits = logits.masked_fill(masks <= 0, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(actions)
            ratio = torch.exp(logp - old_logp)
            clipped = torch.clamp(ratio, 1 - self.cfg.clip_ratio, 1 + self.cfg.clip_ratio) * adv
            policy_loss = -torch.min(ratio * adv, clipped).mean()
            value_loss = nn.functional.mse_loss(value, returns)
            entropy = dist.entropy().mean()
            loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
            self.optimizer.step()
            last_loss = float(loss.item())
        return {"ppo_loss": last_loss}

    def save(self, path: str) -> None:
        torch.save({"model_state": self.net.state_dict()}, path)

    def load(self, path: str) -> None:
        data = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(data, dict) and "model_state" in data:
            self.net.load_state_dict(data["model_state"])
        elif isinstance(data, dict) and "model" in data:
            self.net.load_state_dict(data["model"])
        else:
            self.net.load_state_dict(data)


def compute_gae(rewards, values, dones, gamma: float, lam: float):
    adv = np.zeros_like(rewards, dtype=np.float32)
    last = 0.0
    next_value = 0.0
    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
        next_value = values[t]
    returns = adv + values
    return adv, returns
