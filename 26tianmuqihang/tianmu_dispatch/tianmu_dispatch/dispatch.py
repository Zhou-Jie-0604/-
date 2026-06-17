from __future__ import annotations

import random
from dataclasses import dataclass

from .config import (
    DAY_NAMES,
    TASK_PRIORITY,
    TASK_TYPE_CODES,
    SimulationConfig,
)
from .cost_model import vrptw_task_cost
from .entities import Task, TaskResult, Truck, WeatherEvent
from .graph import CompleteDirectedGraph


def minute_to_clock(minute: int) -> str:
    minute = max(0, min(24 * 60 - 1, int(minute)))
    return f"{minute // 60:02d}:{minute % 60:02d}"


def time_in_weather(minute: int, weather_events: list[WeatherEvent]) -> WeatherEvent | None:
    for event in weather_events:
        if event.start_minute <= minute <= event.end_minute:
            return event
    return None


@dataclass
class RoutePlan:
    route: list[int]
    refuel_station: int | None
    refuel_type: str | None
    depart_minute: int
    arrive_customer: int
    end_minute: int
    distance_km: float
    loaded_distance_km: float
    empty_distance_km: float
    energy_used: float
    weather_delay: int
    extreme_weather: bool
    wait_minutes: int
    delay_minutes: int


class DispatchEngine:
    """按申报书优先级：补能 > 紧急任务 > 冲突/拥堵等待；并计入 VRPTW 成本。"""

    def __init__(self, config: SimulationConfig, graph: CompleteDirectedGraph, rng: random.Random) -> None:
        self.config = config
        self.graph = graph
        self.rng = rng

    def select_truck(self, task: Task, trucks: list[Truck]) -> Truck:
        feasible = [t for t in trucks if self.is_feasible(t, task)]
        if not feasible:
            feasible = list(trucks)
        return min(
            feasible,
            key=lambda t: (
                max(t.available_minute, task.accept_minute),
                -self._type_match_score(t, task),
                t.completed_tasks,
                t.empty_rate,
            ),
        )

    def is_feasible(self, truck: Truck, task: Task) -> bool:
        if task.weight_kg > truck.capacity_kg:
            return False
        if task.task_type == "cold_chain" and not truck.can_cold_chain:
            return False
        if task.task_type == "dangerous" and not truck.can_dangerous:
            return False
        route_dist = (
            self.graph.distance_km(self.config.start_depot, task.destination)
            + self.graph.distance_km(task.destination, self.config.return_depot)
        )
        return route_dist <= truck.max_distance_km

    def plan_route(self, task: Task, truck: Truck, weather_events: list[WeatherEvent]) -> RoutePlan:
        depart = max(task.accept_minute, truck.available_minute)
        route = [self.config.start_depot]
        refuel_station = None
        refuel_type = None

        direct_dist = self.graph.distance_km(self.config.start_depot, task.destination)
        return_dist = self.graph.distance_km(task.destination, self.config.return_depot)
        energy_need = (direct_dist + return_dist) * truck.energy_per_100km / 100.0

        if truck.energy - energy_need < truck.max_energy * self.config.min_energy_ratio:
            refuel_station = self._nearest_refuel(truck, self.config.start_depot)
            refuel_type = "charge" if truck.energy_type == "electric" else "fuel"
            route.append(refuel_station)
            depart += self.config.full_charge_minutes if refuel_type == "charge" else self.config.full_fuel_minutes
            truck.energy = truck.max_energy

        route.extend([task.destination, self.config.return_depot])

        speed_factor = self.speed_factor(depart, weather_events)
        weather_event = time_in_weather(depart, weather_events)
        base_travel = self.graph.route_travel_minutes(route, truck.speed_kmph, 1.0)
        actual_travel = self.graph.route_travel_minutes(route, truck.speed_kmph, speed_factor)
        weather_delay = max(0, actual_travel - base_travel)

        arrive_customer = depart + self._travel_to_customer(route, truck, speed_factor)
        service_end = arrive_customer + task.service_minutes
        end = service_end + self._travel_after_customer(route, truck, speed_factor) + self.config.unload_minutes

        wait_minutes = max(0, task.window_start - arrive_customer) if arrive_customer < task.window_start else 0
        delay_minutes = max(0, service_end - task.window_end)

        route_distance = self.graph.route_distance(route)
        loaded_idx = route.index(task.destination)
        loaded_distance = self.graph.distance_km(route[loaded_idx - 1], task.destination)
        empty_distance = route_distance - loaded_distance

        return RoutePlan(
            route=route,
            refuel_station=refuel_station,
            refuel_type=refuel_type,
            depart_minute=depart,
            arrive_customer=arrive_customer,
            end_minute=end,
            distance_km=route_distance,
            loaded_distance_km=loaded_distance,
            empty_distance_km=max(0.0, empty_distance),
            energy_used=route_distance * truck.energy_per_100km / 100.0,
            weather_delay=weather_delay,
            extreme_weather=weather_event is not None,
            wait_minutes=wait_minutes,
            delay_minutes=delay_minutes,
        )

    def execute(self, task: Task, truck: Truck, weather_events: list[WeatherEvent]) -> TaskResult:
        plan = self.plan_route(task, truck, weather_events)
        vehicle_used = not truck.used_today
        truck.used_today = True
        truck.energy = max(0.0, truck.energy - plan.energy_used)
        truck.location = self.config.return_depot
        truck.available_minute = plan.end_minute
        truck.busy_until = plan.end_minute
        truck.status = truck.status  # 周仿真按任务串行更新
        truck.total_distance_km += plan.distance_km
        truck.loaded_distance_km += plan.loaded_distance_km
        truck.empty_distance_km += plan.empty_distance_km
        truck.completed_tasks += 1

        vrptw_cost = vrptw_task_cost(
            vehicle_used=vehicle_used,
            distance_km=plan.distance_km,
            wait_minutes=plan.wait_minutes,
            delay_minutes=plan.delay_minutes,
        )
        reward = self.config.reward.completed
        reward += self.config.reward.priority * task.priority
        reward -= self.config.reward.timeout_per_min * plan.delay_minutes
        reward -= self.config.reward.empty_km * plan.empty_distance_km
        reward -= self.config.reward.energy * plan.energy_used
        if plan.refuel_station is not None:
            reward -= self.config.reward.charging_stop
        if plan.extreme_weather:
            reward -= self.config.reward.weather_delay * plan.weather_delay
        reward -= self.config.reward.vrptw_cost_scale * vrptw_cost

        on_time = plan.end_minute <= task.window_end
        return TaskResult(
            task_id=task.task_id,
            day=task.day,
            day_name=DAY_NAMES[task.day],
            accept_time=minute_to_clock(task.accept_minute),
            start_time=minute_to_clock(plan.depart_minute),
            end_time=minute_to_clock(plan.end_minute),
            window_start=minute_to_clock(task.window_start),
            window_end=minute_to_clock(task.window_end),
            task_type=task.task_type,
            task_type_code=TASK_TYPE_CODES[task.task_type],
            priority=task.priority,
            destination=task.destination,
            weight_kg=task.weight_kg,
            truck_id=truck.truck_id,
            truck_type=truck.truck_type,
            route=plan.route,
            refuel_station=plan.refuel_station,
            refuel_type=plan.refuel_type,
            extreme_weather=plan.extreme_weather,
            weather_delay_minutes=plan.weather_delay,
            on_time=on_time,
            timeout_minutes=plan.delay_minutes,
            wait_minutes=plan.wait_minutes,
            distance_km=round(plan.distance_km, 3),
            empty_distance_km=round(plan.empty_distance_km, 3),
            loaded_distance_km=round(plan.loaded_distance_km, 3),
            energy_used=round(plan.energy_used, 3),
            vrptw_cost=vrptw_cost,
            reward=round(reward, 3),
            route_points=[(self.graph.nodes[n].x, self.graph.nodes[n].y) for n in plan.route],
        )

    def _nearest_refuel(self, truck: Truck, start: int) -> int:
        stations = (
            self.config.charge_station_ids
            if truck.energy_type == "electric"
            else self.config.fuel_station_ids
        )
        return min(stations, key=lambda s: self.graph.distance_km(start, s))

    def speed_factor(self, minute: int, weather_events: list[WeatherEvent]) -> float:
        factor = self.config.normal_weather_speed_factor
        am_s, am_e = self.config.peak_morning
        pm_s, pm_e = self.config.peak_evening
        if am_s <= minute <= am_e or pm_s <= minute <= pm_e:
            factor *= self.config.peak_slow_factor
        event = time_in_weather(minute, weather_events)
        if event is not None:
            factor *= event.speed_factor
        return factor

    def _travel_to_customer(self, route: list[int], truck: Truck, speed_factor: float) -> int:
        dest = route[-2]
        minutes = 0
        for i in range(len(route) - 2):
            minutes += self.graph.travel_minutes(route[i], route[i + 1], truck.speed_kmph, speed_factor)
        if route[-2] != dest:
            minutes += self.graph.travel_minutes(route[-3], dest, truck.speed_kmph, speed_factor)
        return minutes + self.config.load_minutes

    def _travel_after_customer(self, route: list[int], truck: Truck, speed_factor: float) -> int:
        customer = route[-2]
        return self.graph.travel_minutes(customer, route[-1], truck.speed_kmph, speed_factor)

    @staticmethod
    def _type_match_score(truck: Truck, task: Task) -> int:
        if task.task_type == "emergency":
            return 3
        if task.task_type == "cold_chain" and truck.can_cold_chain:
            return 2
        if task.task_type == "dangerous" and truck.can_dangerous:
            return 2
        return 1
