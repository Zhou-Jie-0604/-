from __future__ import annotations

from .config import C_DELAY, C_FIXED, C_UNIT, C_WAIT


def vrptw_task_cost(
    *,
    vehicle_used: bool,
    distance_km: float,
    wait_minutes: int,
    delay_minutes: int,
) -> float:
    """
    单任务 VRPTW 成本（建模设计目标函数分量）：
    Z = C_fixed * y_k + C_unit * d_ij + C_wait * wait + C_delay * delay
    """
    cost = 0.0
    if vehicle_used:
        cost += C_FIXED
    cost += C_UNIT * distance_km
    cost += C_WAIT * max(0, wait_minutes)
    cost += C_DELAY * max(0, delay_minutes)
    return round(cost, 3)
