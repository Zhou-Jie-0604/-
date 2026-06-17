from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .config import DAY_NAMES
from .entities import TaskResult, Truck


@dataclass
class WeeklyMetrics:
    total_tasks: int
    completed_tasks: int
    on_time_tasks: int
    weekly_completion_rate: float
    weekly_on_time_rate: float
    daily_on_time_rates: dict[str, float]
    avg_timeout_minutes: float
    total_distance_km: float
    total_empty_distance_km: float
    weekly_empty_rate: float
    avg_energy_used: float
    total_vrptw_cost: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_weekly_metrics(results: list[TaskResult], trucks: list[Truck]) -> WeeklyMetrics:
    total = len(results)
    on_time = sum(1 for r in results if r.on_time)
    timeout = [r.timeout_minutes for r in results]
    total_distance = sum(t.total_distance_km for t in trucks)
    empty_distance = sum(t.empty_distance_km for t in trucks)
    energy = [r.energy_used for r in results]
    vrptw = sum(r.vrptw_cost for r in results)

    daily_rates: dict[str, float] = {}
    for day_name in DAY_NAMES:
        rows = [r for r in results if r.day_name == day_name]
        daily_rates[day_name] = sum(1 for r in rows if r.on_time) / len(rows) if rows else 0.0

    return WeeklyMetrics(
        total_tasks=total,
        completed_tasks=total,
        on_time_tasks=on_time,
        weekly_completion_rate=total / total if total else 0.0,
        weekly_on_time_rate=on_time / total if total else 0.0,
        daily_on_time_rates=daily_rates,
        avg_timeout_minutes=float(np.mean(timeout)) if timeout else 0.0,
        total_distance_km=round(total_distance, 3),
        total_empty_distance_km= round(empty_distance, 3),
        weekly_empty_rate=empty_distance / total_distance if total_distance > 1e-9 else 0.0,
        avg_energy_used=float(np.mean(energy)) if energy else 0.0,
        total_vrptw_cost=round(vrptw, 3),
    )
