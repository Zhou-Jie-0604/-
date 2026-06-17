from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict
from pathlib import Path

from .config import DAY_NAMES, SimulationConfig
from .dispatch import DispatchEngine
from .entities import Task, TaskResult, WeatherEvent
from .env import CityLogisticsEnv
from .metrics import compute_weekly_metrics


class WeeklySimulator:
    """一周工作量仿真：输出每日任务、派车、路线、补能、极端天气与完成率。"""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()
        self.env = CityLogisticsEnv(self.config)
        self.rng = random.Random(self.config.seed)

    @property
    def nodes(self):
        return self.env.nodes

    @property
    def graph(self):
        return self.env.graph

    def run(self) -> dict:
        all_results: list[TaskResult] = []
        day_tasks: dict[str, list[Task]] = {}
        day_weather: dict[str, list[WeatherEvent]] = {}
        trucks = self.env.trucks
        dispatcher = DispatchEngine(self.config, self.graph, self.rng)

        for day in range(self.config.days):
            for truck in trucks:
                truck.reset_daily(self.config.start_depot)
            tasks = self.env._generate_day_tasks(day)
            weather_events = self.env._generate_weather_events(day)
            day_tasks[DAY_NAMES[day]] = tasks
            day_weather[DAY_NAMES[day]] = weather_events

            for task in tasks:
                truck = dispatcher.select_truck(task, trucks)
                result = dispatcher.execute(task, truck, weather_events)
                all_results.append(result)

        metrics = compute_weekly_metrics(all_results, trucks)
        daily_logs = self._build_daily_logs(all_results)

        return {
            "config": self.config,
            "nodes": self.nodes,
            "graph": self.graph,
            "trucks": trucks,
            "day_tasks": day_tasks,
            "day_weather": day_weather,
            "results": all_results,
            "metrics": metrics,
            "daily_logs": daily_logs,
        }

    def _build_daily_logs(self, results: list[TaskResult]) -> dict[str, list[dict]]:
        logs: dict[str, list[dict]] = {name: [] for name in DAY_NAMES}
        for r in results:
            logs[r.day_name].append(
                {
                    "任务编号": r.task_id,
                    "接受时间": r.accept_time,
                    "开始时间": r.start_time,
                    "结束时间": r.end_time,
                    "时间窗": f"[{r.window_start}, {r.window_end}]",
                    "任务类型": r.task_type,
                    "优先级": r.priority,
                    "目的节点": r.destination,
                    "指派卡车": f"T{r.truck_id}({r.truck_type})",
                    "行驶路线": "->".join(map(str, r.route)),
                    "补能站点": r.refuel_station,
                    "补能类型": r.refuel_type,
                    "极端天气减速": "是" if r.extreme_weather else "否",
                    "是否按时完成": "是" if r.on_time else "否",
                    "延误(分钟)": r.timeout_minutes,
                    "VRPTW成本": r.vrptw_cost,
                }
            )
        return logs


def save_weekly_outputs(bundle: dict, output_dir: str | Path) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results: list[TaskResult] = bundle["results"]
    metrics = bundle["metrics"]

    csv_path = output / "weekly_task_results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "task_id", "day", "day_name", "accept_time", "start_time", "end_time",
            "window_start", "window_end", "task_type", "task_type_code", "priority",
            "destination", "weight_kg", "truck_id", "truck_type", "route",
            "refuel_station", "refuel_type", "extreme_weather", "weather_delay_minutes",
            "on_time", "timeout_minutes", "wait_minutes", "distance_km",
            "empty_distance_km", "loaded_distance_km", "energy_used", "vrptw_cost", "reward",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            data = {k: getattr(row, k) for k in fieldnames}
            data["route"] = "->".join(map(str, row.route))
            writer.writerow(data)

    json_path = output / "weekly_task_results.json"
    json_path.write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary_path = output / "weekly_summary.json"
    summary_path.write_text(
        json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    daily_path = output / "daily_task_logs.json"
    daily_path.write_text(
        json.dumps(bundle["daily_logs"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_path = output / "weekly_report.txt"
    lines = [
        "=" * 60,
        "天目启航 - 一周物流调度仿真报告",
        "=" * 60,
        f"总任务数: {metrics.total_tasks}",
        f"完成任务数: {metrics.completed_tasks}",
        f"周完成率: {metrics.weekly_completion_rate:.2%}",
        f"按时完成数: {metrics.on_time_tasks}",
        f"周按时完成率: {metrics.weekly_on_time_rate:.2%}",
        f"总行驶距离(km): {metrics.total_distance_km}",
        f"周空载率: {metrics.weekly_empty_rate:.2%}",
        f"平均延误(分钟): {metrics.avg_timeout_minutes:.2f}",
        "",
    ]
    for day_name, logs in bundle["daily_logs"].items():
        on_time = sum(1 for x in logs if x["是否按时完成"] == "是")
        lines.append(f"【{day_name}】任务 {len(logs)} 单，按时 {on_time} 单，按时率 {on_time/len(logs):.2%}" if logs else f"【{day_name}】无任务")
    lines.append("")
    lines.append("--- 每日任务明细（节选首条）---")
    for day_name, logs in bundle["daily_logs"].items():
        if logs:
            lines.append(f"\n{day_name}: {json.dumps(logs[0], ensure_ascii=False)}")
    report_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "csv": csv_path,
        "json": json_path,
        "summary": summary_path,
        "daily": daily_path,
        "report": report_path,
    }
