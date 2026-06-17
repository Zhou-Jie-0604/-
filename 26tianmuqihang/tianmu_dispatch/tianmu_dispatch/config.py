from __future__ import annotations

from dataclasses import dataclass, field

# 星期名称（一周仿真）
DAY_NAMES = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

# 任务类型编号（数学建模 2.5）
TASK_TYPE_CODES = {
    "normal": 0,       # 普通配送
    "cold_chain": 1,   # 冷链
    "dangerous": 2,    # 危险品
    "emergency": 3,    # 紧急
}
TASK_TYPE_NAMES = {v: k for k, v in TASK_TYPE_CODES.items()}

# 节点类型编号
NODE_TYPE_CODES = {
    "start_depot": 0,
    "customer": 1,
    "charge_station": 2,
    "fuel_station": 3,
    "return_depot": 4,
}

# 卡车类型编号
TRUCK_TYPE_CODES = {
    "general": 0,
    "cold_chain": 1,
    "dangerous": 2,
    "large_general": 3,
}

# VRPTW 目标函数成本系数（建模设计 表）
C_FIXED = 200.0   # 启用一辆车固定成本
C_UNIT = 5.0      # 单位距离行驶成本（元/km）
C_WAIT = 10.0     # 单位时间早到等待惩罚（元/分钟）
C_DELAY = 20.0    # 单位时间晚到延误惩罚（元/分钟）

# 任务类型 -> 默认优先级（1最低，5最高）
TASK_PRIORITY = {
    "normal": 2,
    "cold_chain": 3,
    "dangerous": 4,
    "emergency": 5,
}

# 任务类型采样权重（合成数据集）
TASK_TYPE_WEIGHTS = {
    "normal": 0.62,
    "cold_chain": 0.16,
    "dangerous": 0.12,
    "emergency": 0.10,
}


@dataclass(frozen=True)
class TruckSpec:
    truck_type: str
    count: int
    capacity_kg: float      # Q_k 最大载重
    max_energy: float       # 最大电量/油量
    energy_per_100km: float
    speed_kmph: float       # 平均车速 km/h
    max_distance_km: float  # 单次任务最大航程
    energy_type: str = "electric"  # electric | fuel
    can_cold_chain: bool = False
    can_dangerous: bool = False


@dataclass
class RewardWeights:
    """强化学习奖励权重（申报书：多目标复合奖励）"""
    completed: float = 30.0
    priority: float = 5.0
    timeout_per_min: float = 2.0
    empty_km: float = 0.4
    energy: float = 0.15
    charging_stop: float = 3.0
    weather_delay: float = 1.5
    imbalance: float = 0.8
    vrptw_cost_scale: float = 0.02  # 将 VRPTW 成本映射为奖励惩罚


@dataclass
class SimulationConfig:
    seed: int = 2026
    customer_count: int = 12          # 客户节点数 n
    days: int = 7
    day_minutes: int = 24 * 60
    tasks_per_weekday: int = 18
    tasks_per_weekend: int = 12
    max_visible_tasks: int = 8
    decision_interval_min: int = 1    # 决策间隔 1 分钟

    # 装卸与服务
    load_minutes: int = 5
    unload_minutes: int = 6
    service_minutes_customer: int = 6

    # 能源
    min_energy_ratio: float = 0.18
    full_charge_minutes: int = 35
    full_fuel_minutes: int = 20

    # 天气与拥堵
    normal_weather_speed_factor: float = 1.0
    extreme_weather_speed_factor: float = 0.68
    extreme_weather_probability: float = 0.16
    peak_slow_factor: float = 0.82
    peak_morning: tuple[int, int] = (7 * 60, 9 * 60)
    peak_evening: tuple[int, int] = (17 * 60, 19 * 60)

    # 节点：充电站、加油站（嵌入客户节点编号）
    charge_station_ids: tuple[int, ...] = (3, 8)
    fuel_station_ids: tuple[int, ...] = (5, 11)

    reward: RewardWeights = field(default_factory=RewardWeights)

    truck_specs: tuple[TruckSpec, ...] = (
        TruckSpec("general", 2, 100.0, 150.0, 18.0, 52.0, 260.0, "electric"),
        TruckSpec("cold_chain", 1, 80.0, 135.0, 20.0, 48.0, 230.0, "electric", can_cold_chain=True),
        TruckSpec("dangerous", 1, 90.0, 145.0, 21.0, 46.0, 230.0, "fuel", can_dangerous=True),
        TruckSpec("large_general", 1, 150.0, 180.0, 24.0, 42.0, 280.0, "electric"),
    )

    # 节点虚拟坐标（仅用于可视化；距离由完全图矩阵给出）
    depot_coord: tuple[float, float] = (50.0, 50.0)

    @property
    def start_depot(self) -> int:
        return 0

    @property
    def return_depot(self) -> int:
        return self.customer_count + 1

    @property
    def node_count(self) -> int:
        return self.customer_count + 2

    @property
    def truck_count(self) -> int:
        return sum(spec.count for spec in self.truck_specs)

    @property
    def arc_count(self) -> int:
        n = self.node_count
        return n * (n - 1)
