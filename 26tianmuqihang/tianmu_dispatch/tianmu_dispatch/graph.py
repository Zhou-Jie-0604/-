from __future__ import annotations

import math
from dataclasses import dataclass

from .config import SimulationConfig
from .entities import Node


@dataclass(frozen=True)
class Arc:
    """完全有向图 G=(N,A) 中的弧 (i,j)"""
    start: int
    end: int
    distance_km: float


class CompleteDirectedGraph:
    """
    完全有向图 G=(N,A)。
    N={0,1,...,n,n+1}，0 为起始仓库，n+1 为返回仓库，中间为客户节点。
    任意有序节点对 (i,j), i!=j 均存在弧，距离 d_ij 由矩阵给出（非稀疏路网）。
    """

    def __init__(self, nodes: list[Node], config: SimulationConfig) -> None:
        self.config = config
        self.nodes = {node.node_id: node for node in nodes}
        self.node_ids = sorted(self.nodes)
        self.arcs: dict[tuple[int, int], Arc] = {}
        self._distance_matrix: dict[tuple[int, int], float] = {}
        self._build_complete_directed_arcs()

    def _build_complete_directed_arcs(self) -> None:
        for i in self.node_ids:
            for j in self.node_ids:
                if i == j:
                    continue
                dist = self._compute_arc_distance(i, j)
                self._distance_matrix[(i, j)] = dist
                self.arcs[(i, j)] = Arc(i, j, dist)

    def _compute_arc_distance(self, i: int, j: int) -> float:
        """基于节点虚拟坐标的欧氏距离 + 方向修正，保证完全图每条弧有确定距离。"""
        a, b = self.nodes[i], self.nodes[j]
        base = math.hypot(a.x - b.x, a.y - b.y)
        directional = 1.0 + ((i * 17 + j * 31) % 11) / 100.0
        return round(base * directional, 3)

    def distance_km(self, start: int, end: int) -> float:
        if start == end:
            return 0.0
        return self._distance_matrix[(start, end)]

    def travel_minutes(self, start: int, end: int, speed_kmph: float, speed_factor: float) -> int:
        distance = self.distance_km(start, end)
        effective_speed = max(1.0, speed_kmph * max(0.1, speed_factor))
        return max(1, int(math.ceil(distance / effective_speed * 60.0)))

    def route_distance(self, route: list[int]) -> float:
        return sum(self.distance_km(route[i], route[i + 1]) for i in range(len(route) - 1))

    def route_travel_minutes(self, route: list[int], speed_kmph: float, speed_factor: float) -> int:
        return sum(
            self.travel_minutes(route[i], route[i + 1], speed_kmph, speed_factor)
            for i in range(len(route) - 1)
        )

    @property
    def arc_count(self) -> int:
        return len(self.arcs)
