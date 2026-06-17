from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .entities import TruckStatus


class Policy(Protocol):
    def act(self, env) -> int:
        ...


@dataclass
class RandomFeasiblePolicy:
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def act(self, env) -> int:
        mask = env.action_mask()
        feasible = np.flatnonzero(mask > 0)
        return int(self.rng.choice(feasible.tolist()))


class EarliestDeadlinePolicy:
    def act(self, env) -> int:
        visible = env.visible_tasks()
        if not visible:
            return _first_charge_or_wait(env)
        best = min(visible, key=lambda t: t.window_end)
        slot = visible.index(best)
        for truck in env.trucks:
            if truck.status == TruckStatus.IDLE:
                feasible, _ = env._is_task_feasible(truck, best)
                if feasible and truck.available_minute <= env.time:
                    return env.action_for(truck.truck_id, slot)
        return _first_charge_or_wait(env)


class NearestFeasiblePolicy:
    def act(self, env) -> int:
        visible = env.visible_tasks()
        best: tuple[float, int] | None = None
        for slot, task in enumerate(visible):
            for truck in env.trucks:
                if truck.status != TruckStatus.IDLE or truck.available_minute > env.time:
                    continue
                feasible, _ = env._is_task_feasible(truck, task)
                if not feasible:
                    continue
                empty = env.graph.distance_km(truck.location, env.config.start_depot)
                loaded = env.graph.distance_km(env.config.start_depot, task.destination)
                score = empty + loaded - task.priority * 3.0
                action = env.action_for(truck.truck_id, slot)
                if best is None or score < best[0]:
                    best = (score, action)
        if best is not None:
            return best[1]
        return _first_charge_or_wait(env)


class PriorityRulePolicy:
    """申报书/建模优先级：补能 > 紧急 > 冲突等待 > 综合打分派单。"""

    def act(self, env) -> int:
        for truck in env.trucks:
            if (
                truck.status == TruckStatus.IDLE
                and truck.energy < truck.max_energy * env.config.min_energy_ratio * 1.25
            ):
                return env.charge_action_for(truck.truck_id)

        visible = env.visible_tasks()
        candidates: list[tuple[float, int]] = []
        for slot, task in enumerate(visible):
            for truck in env.trucks:
                if truck.status != TruckStatus.IDLE or truck.available_minute > env.time:
                    continue
                feasible, conflict = env._is_task_feasible(truck, task)
                if not feasible:
                    continue
                urgency = task.priority * 10 - max(0, task.window_end - env.time)
                distance = env.graph.distance_km(truck.location, env.config.start_depot)
                distance += env.graph.distance_km(env.config.start_depot, task.destination)
                score = urgency * 100 - distance - conflict
                candidates.append((score, env.action_for(truck.truck_id, slot)))
        if candidates:
            return max(candidates)[1]
        return _first_charge_or_wait(env)


def _first_charge_or_wait(env) -> int:
    mask = env.action_mask()
    feasible = np.flatnonzero(mask > 0)
    return int(feasible[0]) if len(feasible) else env.action_dim - 1


def run_episode(env, policy: Policy, seed: int | None = None) -> tuple[float, dict]:
    env.reset(seed=seed)
    total_reward = 0.0
    decisions = 0
    total_latency_ms = 0.0
    done = False
    while not done:
        tic = time.perf_counter()
        action = policy.act(env)
        total_latency_ms += (time.perf_counter() - tic) * 1000.0
        _, reward, done, info = env.step(action)
        total_reward += reward
        decisions += 1
        if decisions > 5000:
            break
    metrics = env.metrics()
    metrics["total_reward"] = total_reward
    metrics["avg_decision_latency_ms"] = total_latency_ms / max(decisions, 1)
    return total_reward, metrics


def evaluate_policy(env_factory, policy_factory, episodes: int = 10, seed: int = 0) -> dict:
    rows = []
    for i in range(episodes):
        env = env_factory()
        policy = policy_factory()
        _, metrics = run_episode(env, policy, seed + i)
        rows.append(metrics)
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}
