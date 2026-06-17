from __future__ import annotations

import random
from collections import deque

import numpy as np

from .config import (
    TASK_PRIORITY,
    TASK_TYPE_CODES,
    TASK_TYPE_WEIGHTS,
    SimulationConfig,
)
from .dispatch import DispatchEngine
from .entities import Node, Task, Truck, TruckStatus, WeatherEvent
from .graph import CompleteDirectedGraph


class CityLogisticsEnv:
    """
    高动态城市物流强化学习环境（申报书：离散事件 + 1 分钟决策间隔）。
    状态：时间、天气、可见任务队列、车辆位置/电量/忙碌状态。
    动作：为某辆车分配可见任务槽位，或执行补能。
    """

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()
        self.rng = random.Random(self.config.seed)
        self.np_rng = np.random.default_rng(self.config.seed)
        self.nodes: list[Node] = []
        self.graph: CompleteDirectedGraph | None = None
        self.trucks: list[Truck] = []
        self.tasks: list[Task] = []
        self.pending: deque[Task] = deque()
        self.weather_events: list[WeatherEvent] = []
        self.dispatcher: DispatchEngine | None = None
        self.time = 0
        self.day = 0
        self.total_reward = 0.0
        self.completed = 0
        self.on_time = 0
        self._node_busy_until: dict[int, int] = {}
        self.reset()

    @property
    def observation_dim(self) -> int:
        return len(self._observation())

    @property
    def action_dim(self) -> int:
        return self.config.truck_count * self.config.max_visible_tasks + self.config.truck_count

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.config.seed = seed
            self.rng = random.Random(seed)
            self.np_rng = np.random.default_rng(seed)
        self.nodes = self._generate_nodes()
        self.graph = CompleteDirectedGraph(self.nodes, self.config)
        self.trucks = self._generate_trucks()
        self.dispatcher = DispatchEngine(self.config, self.graph, self.rng)
        self.tasks = self._generate_day_tasks(day=0)
        self.pending = deque(sorted(self.tasks, key=lambda t: (t.accept_minute, -t.priority)))
        self.weather_events = self._generate_weather_events(day=0)
        self.time = 0
        self.day = 0
        self.total_reward = 0.0
        self.completed = 0
        self.on_time = 0
        self._node_busy_until = {n.node_id: 0 for n in self.nodes}
        self._release_tasks_until(self.time)
        return self._observation()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if self.time >= self.config.day_minutes:
            return self._observation(), 0.0, True, self.metrics()

        reward = -1.0
        visible = self.visible_tasks()
        truck_count = self.config.truck_count
        max_visible = self.config.max_visible_tasks

        if action < truck_count * max_visible:
            truck_id = action // max_visible
            slot = action % max_visible
            if slot < len(visible):
                task = visible[slot]
                truck = self.trucks[truck_id]
                feasible, conflict_penalty = self._is_task_feasible(truck, task)
                if feasible and truck.status == TruckStatus.IDLE and truck.available_minute <= self.time:
                    result = self.dispatcher.execute(task, truck, self.weather_events)
                    self.time = truck.available_minute
                    self.completed += 1
                    self.on_time += int(result.on_time)
                    reward = result.reward
                    self._remove_task(task)
                    self._mark_node_busy(task.destination, truck.available_minute)
                else:
                    reward = -20.0 - conflict_penalty
        else:
            truck_id = action - truck_count * max_visible
            if truck_id < len(self.trucks):
                reward = self._do_charge(self.trucks[truck_id])

        self.time += self.config.decision_interval_min
        self._release_tasks_until(self.time)
        self._update_truck_status()
        self.total_reward += reward
        done = self.time >= self.config.day_minutes and not self.pending and not self.visible_tasks()
        return self._observation(), reward, done, self.metrics()

    def visible_tasks(self) -> list[Task]:
        return [t for t in self.pending if t.accept_minute <= self.time][: self.config.max_visible_tasks]

    def action_for(self, truck_id: int, slot: int) -> int:
        return truck_id * self.config.max_visible_tasks + slot

    def charge_action_for(self, truck_id: int) -> int:
        return self.config.truck_count * self.config.max_visible_tasks + truck_id

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_dim, dtype=np.float32)
        visible = self.visible_tasks()
        for slot, task in enumerate(visible):
            for truck in self.trucks:
                feasible, _ = self._is_task_feasible(truck, task)
                if feasible and truck.status == TruckStatus.IDLE and truck.available_minute <= self.time:
                    mask[self.action_for(truck.truck_id, slot)] = 1.0
        for truck in self.trucks:
            if truck.status == TruckStatus.IDLE and truck.energy < truck.max_energy * self.config.min_energy_ratio * 1.2:
                mask[self.charge_action_for(truck.truck_id)] = 1.0
        if mask.sum() == 0:
            mask[-1] = 1.0
        return mask

    def metrics(self) -> dict:
        total = max(1, len(self.tasks))
        return {
            "completed_tasks": self.completed,
            "total_tasks": len(self.tasks),
            "completion_rate": self.completed / total,
            "on_time_rate": self.on_time / max(1, self.completed),
            "total_reward": self.total_reward,
            "time": self.time,
        }

    def _is_task_feasible(self, truck: Truck, task: Task) -> tuple[bool, float]:
        if not self.dispatcher.is_feasible(truck, task):
            return False, 0.0
        conflict = 0.0
        busy_until = self._node_busy_until.get(task.destination, 0)
        if busy_until > self.time:
            conflict = (busy_until - self.time) * 0.5
        return True, conflict

    def _do_charge(self, truck: Truck) -> float:
        if truck.status != TruckStatus.IDLE:
            return -5.0
        station = self.dispatcher._nearest_refuel(truck, truck.location)
        minutes = self.config.full_charge_minutes if truck.energy_type == "electric" else self.config.full_fuel_minutes
        travel = self.graph.travel_minutes(truck.location, station, truck.speed_kmph, 1.0)
        truck.energy = truck.max_energy
        truck.location = station
        truck.available_minute = self.time + travel + minutes
        truck.busy_until = truck.available_minute
        truck.status = TruckStatus.BUSY
        return -self.config.reward.charging_stop

    def _generate_nodes(self) -> list[Node]:
        nodes = [
            Node(
                self.config.start_depot,
                "start_depot",
                self.config.depot_coord[0],
                self.config.depot_coord[1],
            )
        ]
        for node_id in range(1, self.config.customer_count + 1):
            if node_id in self.config.charge_station_ids:
                ntype = "charge_station"
            elif node_id in self.config.fuel_station_ids:
                ntype = "fuel_station"
            else:
                ntype = "customer"
            nodes.append(
                Node(
                    node_id,
                    ntype,
                    float(self.rng.uniform(5, 95)),
                    float(self.rng.uniform(5, 95)),
                    service_minutes=self.config.service_minutes_customer,
                )
            )
        nodes.append(
            Node(
                self.config.return_depot,
                "return_depot",
                self.config.depot_coord[0],
                self.config.depot_coord[1],
            )
        )
        return nodes

    def _generate_trucks(self) -> list[Truck]:
        trucks: list[Truck] = []
        tid = 0
        for spec in self.config.truck_specs:
            for _ in range(spec.count):
                t = Truck(
                    truck_id=tid,
                    truck_type=spec.truck_type,
                    capacity_kg=spec.capacity_kg,
                    max_energy=spec.max_energy,
                    energy_per_100km=spec.energy_per_100km,
                    speed_kmph=spec.speed_kmph,
                    max_distance_km=spec.max_distance_km,
                    energy_type=spec.energy_type,
                    can_cold_chain=spec.can_cold_chain,
                    can_dangerous=spec.can_dangerous,
                )
                t.reset_daily(self.config.start_depot)
                trucks.append(t)
                tid += 1
        return trucks

    def _generate_day_tasks(self, day: int) -> list[Task]:
        count = self.config.tasks_per_weekend if day >= 5 else self.config.tasks_per_weekday
        tasks: list[Task] = []
        for idx in range(count):
            accept = int(self.np_rng.integers(0, 24 * 60))
            task_type = self._sample_task_type()
            priority = TASK_PRIORITY[task_type]
            width = int(self.np_rng.integers(60, 180))
            window_start = accept + int(self.np_rng.integers(10, 50))
            window_end = min(window_start + width, self.config.day_minutes - 1)
            tasks.append(
                Task(
                    task_id=day * 1000 + idx,
                    day=day,
                    accept_minute=accept,
                    destination=int(self.np_rng.integers(1, self.config.customer_count + 1)),
                    weight_kg=round(float(self.np_rng.uniform(8, min(95, 140))), 2),
                    priority=priority,
                    task_type=task_type,
                    window_start=window_start,
                    window_end=window_end,
                    service_minutes=self.config.service_minutes_customer,
                )
            )
        return sorted(tasks, key=lambda t: (t.accept_minute, -t.priority))

    def _generate_weather_events(self, day: int) -> list[WeatherEvent]:
        events: list[WeatherEvent] = []
        if self.rng.random() < self.config.extreme_weather_probability:
            start = int(self.np_rng.integers(8 * 60, 18 * 60))
            duration = int(self.np_rng.integers(60, 180))
            events.append(
                WeatherEvent(
                    day,
                    start,
                    min(start + duration, self.config.day_minutes - 1),
                    self.config.extreme_weather_speed_factor,
                    "暴雨/大风",
                )
            )
        return events

    def _sample_task_type(self) -> str:
        r = self.rng.random()
        cum = 0.0
        for name, w in TASK_TYPE_WEIGHTS.items():
            cum += w
            if r <= cum:
                return name
        return "normal"

    def _release_tasks_until(self, minute: int) -> None:
        pass  # pending 已在 reset 时按 accept 排序，visible_tasks 过滤

    def _remove_task(self, task: Task) -> None:
        self.pending = deque([t for t in self.pending if t.task_id != task.task_id])

    def _mark_node_busy(self, node_id: int, until: int) -> None:
        self._node_busy_until[node_id] = max(self._node_busy_until.get(node_id, 0), until)

    def _update_truck_status(self) -> None:
        for truck in self.trucks:
            if truck.busy_until <= self.time:
                truck.status = TruckStatus.IDLE

    def _observation(self) -> np.ndarray:
        visible = self.visible_tasks()
        feat = [self.time / self.config.day_minutes, len(visible) / self.config.max_visible_tasks]
        if visible:
            t = visible[0]
            feat.extend(
                [
                    t.destination / self.config.return_depot,
                    t.weight_kg / 150.0,
                    t.priority / 5.0,
                    t.window_end / self.config.day_minutes,
                    TASK_TYPE_CODES[t.task_type] / 3.0,
                ]
            )
        else:
            feat.extend([0.0] * 5)
        for truck in self.trucks:
            feat.extend(
                [
                    truck.location / self.config.return_depot,
                    truck.energy / truck.max_energy,
                    float(truck.status == TruckStatus.IDLE),
                    truck.available_minute / self.config.day_minutes,
                    truck.completed_tasks / 20.0,
                ]
            )
        weather_flag = float(any(e.start_minute <= self.time <= e.end_minute for e in self.weather_events))
        feat.append(weather_flag)
        return np.asarray(feat, dtype=np.float32)
