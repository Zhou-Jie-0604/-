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

from .replay import ReplayBuffer, Transition


@dataclass
class DQNConfig:
    gamma: float = 0.98
    lr: float = 1e-3
    batch_size: int = 64
    replay_size: int = 50_000
    warmup_steps: int = 500
    target_update: int = 250
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 8_000


class QNetwork(nn.Module if nn is not None else object):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, obs_dim: int, action_dim: int, cfg: DQNConfig | None = None, seed: int = 0) -> None:
        if torch is None:
            raise ImportError("DQNAgent requires PyTorch. Install it with: pip install torch")
        self.cfg = cfg or DQNConfig()
        self.action_dim = action_dim
        self.steps = 0
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.q = QNetwork(obs_dim, action_dim)
        self.target = QNetwork(obs_dim, action_dim)
        self.target.load_state_dict(self.q.state_dict())
        self.optimizer = optim.Adam(self.q.parameters(), lr=self.cfg.lr)
        self.replay = ReplayBuffer(self.cfg.replay_size, seed=seed)

    def epsilon(self) -> float:
        frac = min(1.0, self.steps / max(self.cfg.epsilon_decay_steps, 1))
        return self.cfg.epsilon_start + frac * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    def act(self, state: np.ndarray, mask: np.ndarray, greedy: bool = False) -> int:
        feasible = np.flatnonzero(mask > 0)
        if len(feasible) == 0:
            return 0
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.choice(feasible))
        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            q = self.q(state_t).squeeze(0).cpu().numpy()
        q[mask <= 0] = -1e9
        return int(np.argmax(q))

    def observe(self, transition: Transition) -> dict[str, float]:
        self.replay.push(transition)
        self.steps += 1
        if len(self.replay) < max(self.cfg.batch_size, self.cfg.warmup_steps):
            return {}
        loss = self._learn()
        if self.steps % self.cfg.target_update == 0:
            self.target.load_state_dict(self.q.state_dict())
        return {"dqn_loss": loss}

    def _learn(self) -> float:
        batch = self.replay.sample(self.cfg.batch_size)
        states = torch.as_tensor(np.stack([b.state for b in batch]), dtype=torch.float32)
        actions = torch.as_tensor([b.action for b in batch], dtype=torch.long)
        rewards = torch.as_tensor([b.reward for b in batch], dtype=torch.float32)
        next_states = torch.as_tensor(np.stack([b.next_state for b in batch]), dtype=torch.float32)
        dones = torch.as_tensor([b.done for b in batch], dtype=torch.float32)
        next_masks = torch.as_tensor(np.stack([b.next_mask for b in batch]), dtype=torch.float32)

        q = self.q(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_states)
            next_q = next_q.masked_fill(next_masks <= 0, -1e9)
            target = rewards + self.cfg.gamma * (1.0 - dones) * next_q.max(dim=1).values
        loss = nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 5.0)
        self.optimizer.step()
        return float(loss.item())

    def save(self, path: str) -> None:
        torch.save({"model": self.q.state_dict(), "steps": self.steps}, path)

    def load(self, path: str) -> None:
        data = torch.load(path, map_location="cpu")
        self.q.load_state_dict(data["model"])
        self.target.load_state_dict(self.q.state_dict())
        self.steps = int(data.get("steps", 0))
