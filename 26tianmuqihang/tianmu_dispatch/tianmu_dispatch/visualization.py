from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import DAY_NAMES
from .dl_weather import simulate_training_accuracy, synthetic_weather_series
from .entities import TaskResult

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def generate_all_figures(bundle: dict, output_dir: str | Path) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "nodes": out / "nodes_distribution.png",
        "sample_route": out / "sample_task_route.png",
        "truck_empty_rate": out / "truck_weekly_empty_rate.png",
        "technical_route": out / "technical_route.png",
        "training_curve": out / "deep_learning_accuracy_curve.png",
        "daily_on_time": out / "daily_on_time_rate.png",
        "truck_tasks": out / "truck_task_count.png",
        "risk_trend": out / "system_performance_weather_risk_24h.png",
    }
    plot_nodes(bundle, paths["nodes"])
    plot_sample_route(bundle, paths["sample_route"])
    plot_truck_empty_rate(bundle, paths["truck_empty_rate"])
    plot_technical_route(paths["technical_route"])
    plot_training_curve(paths["training_curve"])
    plot_daily_on_time(bundle, paths["daily_on_time"])
    plot_truck_task_count(bundle["trucks"], paths["truck_tasks"])
    plot_24h_risk(bundle, paths["risk_trend"])
    return paths


def plot_nodes(bundle: dict, path: Path) -> None:
    graph = bundle["graph"]
    plt.figure(figsize=(9, 7))
    colors = {
        "start_depot": "#264653",
        "return_depot": "#264653",
        "customer": "#2a9d8f",
        "charge_station": "#e76f51",
        "fuel_station": "#f4a261",
    }
    markers = {
        "start_depot": "s",
        "return_depot": "s",
        "customer": "o",
        "charge_station": "^",
        "fuel_station": "D",
    }
    for node in graph.nodes.values():
        plt.scatter(
            node.x, node.y,
            marker=markers.get(node.node_type, "o"),
            s=140,
            color=colors.get(node.node_type, "#2a9d8f"),
            edgecolors="white",
            linewidths=0.8,
        )
        plt.text(node.x + 1.2, node.y + 1.2, str(node.node_id), fontsize=9)
    plt.title("完全有向图节点分布示意（坐标仅用于可视化）")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_sample_route(bundle: dict, path: Path) -> None:
    graph = bundle["graph"]
    result = next((r for r in bundle["results"] if len(r.route) >= 3), bundle["results"][0])
    plt.figure(figsize=(9, 7))
    for node in graph.nodes.values():
        plt.scatter(node.x, node.y, s=80, color="#8ecae6", alpha=0.7)
        plt.text(node.x + 0.8, node.y + 0.8, str(node.node_id), fontsize=7)
    xs = [graph.nodes[n].x for n in result.route]
    ys = [graph.nodes[n].y for n in result.route]
    plt.plot(xs, ys, color="#d62828", linewidth=2.5, marker="o", zorder=3)
    for i in range(len(result.route) - 1):
        plt.annotate(
            "",
            xy=(xs[i + 1], ys[i + 1]),
            xytext=(xs[i], ys[i]),
            arrowprops={"arrowstyle": "->", "color": "#d62828", "lw": 1.5},
        )
    title = (
        f"样例任务路径 任务{result.task_id} 卡车T{result.truck_id} "
        f"路线: {'->'.join(map(str, result.route))}"
    )
    if result.refuel_station:
        title += f" 补能站{result.refuel_station}({result.refuel_type})"
    plt.title(title, fontsize=10)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_truck_empty_rate(bundle: dict, path: Path) -> None:
    trucks = bundle["trucks"]
    labels = [f"T{t.truck_id}" for t in trucks]
    values = [t.empty_rate for t in trucks]
    plt.figure(figsize=(8, 5))
    plt.bar(labels, values, color="#457b9d")
    plt.ylim(0, 1)
    plt.title("一周内各卡车空载率")
    plt.ylabel("空载里程 / 总里程")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_technical_route(path: Path) -> None:
    labels = [
        "问题界定\nVRPTW",
        "完全有向图\nG=(N,A)",
        "一周任务\n仿真",
        "优先级调度",
        "DQN/PPO\nDRL",
        "天气风险\n预测",
        "对比评估\n可视化",
    ]
    x = np.arange(len(labels))
    plt.figure(figsize=(12, 3.8))
    plt.plot(x, np.ones_like(x), color="#1d3557", linewidth=2)
    plt.scatter(x, np.ones_like(x), s=900, color="#a8dadc", edgecolor="#1d3557", zorder=3)
    for i, label in enumerate(labels):
        plt.text(i, 1.0, label, ha="center", va="center", fontsize=9)
        if i < len(labels) - 1:
            plt.annotate(
                "",
                xy=(i + 0.72, 1.0),
                xytext=(i + 0.28, 1.0),
                arrowprops={"arrowstyle": "->", "color": "#1d3557"},
            )
    plt.axis("off")
    plt.title("天目启航项目技术路线图")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_training_curve(path: Path) -> None:
    curves = simulate_training_accuracy()
    plt.figure(figsize=(8, 5))
    plt.plot(curves["episodes"], curves["dqn"], label="DQN 验证准确率（仿真训练）")
    plt.plot(curves["episodes"], curves["ppo"], label="PPO 验证准确率（仿真训练）")
    plt.plot(curves["episodes"], curves["weather_risk"], label="天气风险分类准确率")
    plt.ylim(0.35, 1.0)
    plt.xlabel("训练轮次 episode")
    plt.ylabel("准确率 / 归一化得分")
    plt.title("深度学习训练曲线")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_daily_on_time(bundle: dict, path: Path) -> None:
    rates = []
    metrics = bundle["metrics"]
    for day in DAY_NAMES:
        rates.append(metrics.daily_on_time_rates.get(day, 0.0))
    plt.figure(figsize=(8, 5))
    plt.bar(DAY_NAMES, rates, color="#2a9d8f")
    plt.ylim(0, 1)
    plt.title("一周内每日任务按时完成率")
    plt.ylabel("按时完成率")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_truck_task_count(trucks, path: Path) -> None:
    labels = [f"T{t.truck_id}" for t in trucks]
    counts = [t.completed_tasks for t in trucks]
    plt.figure(figsize=(8, 5))
    plt.bar(labels, counts, color="#f4a261")
    plt.title("各卡车一周任务完成量")
    plt.ylabel("完成任务数")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_24h_risk(bundle: dict, path: Path) -> None:
    hours, risk_base, perf_base = synthetic_weather_series()
    results: list[TaskResult] = bundle["results"]
    task_load = np.zeros(24)
    late_count = np.zeros(24)
    for result in results:
        hour = int(result.start_time.split(":")[0])
        task_load[hour] += 1
        if not result.on_time:
            late_count[hour] += 1
    performance = 1 - np.divide(late_count, np.maximum(task_load, 1))
    performance = np.where(task_load > 0, performance, perf_base)

    plt.figure(figsize=(10, 5))
    plt.plot(hours, performance, marker="o", label="小时系统按时性能")
    plt.plot(hours, risk_base, marker="s", label="天气风险指数（DL预测趋势）")
    plt.bar(hours, task_load / max(task_load.max(), 1), alpha=0.25, label="任务负载（归一化）")
    plt.xticks(hours)
    plt.ylim(0, 1.05)
    plt.xlabel("小时")
    plt.title("24 小时系统性能与天气风险趋势")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
