from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TruckStatus(str, Enum):
    IDLE = "idle"
    BUSY = "busy"
    CHARGING = "charging"


@dataclass(frozen=True)
class Node:
    """节点：0 起始仓，1..n 客户/站点，n+1 返回仓"""
    node_id: int
    node_type: str
    x: float
    y: float
    service_minutes: int = 0


@dataclass
class Task:
    task_id: int
    day: int
    accept_minute: int
    destination: int
    weight_kg: float
    priority: int
    task_type: str
    window_start: int   # e_i
    window_end: int     # l_i
    service_minutes: int = 6
    status: str = "pending"


@dataclass
class Truck:
    truck_id: int
    truck_type: str
    capacity_kg: float
    max_energy: float
    energy_per_100km: float
    speed_kmph: float
    max_distance_km: float
    energy_type: str = "electric"
    can_cold_chain: bool = False
    can_dangerous: bool = False
    location: int = 0
    energy: float = 0.0
    available_minute: int = 0
    status: TruckStatus = TruckStatus.IDLE
    busy_until: int = 0
    total_distance_km: float = 0.0
    loaded_distance_km: float = 0.0
    empty_distance_km: float = 0.0
    completed_tasks: int = 0
    used_today: bool = False

    def reset_daily(self, depot: int) -> None:
        self.location = depot
        self.energy = self.max_energy
        self.available_minute = 0
        self.status = TruckStatus.IDLE
        self.busy_until = 0
        self.used_today = False

    @property
    def empty_rate(self) -> float:
        if self.total_distance_km <= 1e-9:
            return 0.0
        return self.empty_distance_km / self.total_distance_km


@dataclass
class WeatherEvent:
    day: int
    start_minute: int
    end_minute: int
    speed_factor: float
    label: str = "extreme"


@dataclass
class TaskResult:
    task_id: int
    day: int
    day_name: str
    accept_time: str
    start_time: str
    end_time: str
    window_start: str
    window_end: str
    task_type: str
    task_type_code: int
    priority: int
    destination: int
    weight_kg: float
    truck_id: int
    truck_type: str
    route: list[int]
    refuel_station: int | None
    refuel_type: str | None
    extreme_weather: bool
    weather_delay_minutes: int
    on_time: bool
    timeout_minutes: int
    wait_minutes: int
    distance_km: float
    empty_distance_km: float
    loaded_distance_km: float
    energy_used: float
    vrptw_cost: float
    reward: float
    route_points: list[tuple[float, float]] = field(default_factory=list)
