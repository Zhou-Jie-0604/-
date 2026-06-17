from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random

import numpy as np


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    mask: np.ndarray
    next_mask: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.data: deque[Transition] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, transition: Transition) -> None:
        self.data.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        return self.rng.sample(list(self.data), batch_size)

    def __len__(self) -> int:
        return len(self.data)
