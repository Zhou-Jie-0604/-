"""增强可视化：在所有经典图表基础上，新增任务类型分布、优先级分布、能耗分析等。"""
from __future__ import annotations

from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DAY_NAMES, TASK_TYPE_CODES, TASK_TYPE_NAMES
from .entities import TaskResult, Truck

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ── 色彩方案 ──
COLORS = {
    "normal": "#2a9d8f",
    "cold_chain": "#457b9d",
    "dangerous": "#e76f51",
    "emergency": "#e63946",
    "general": "#2a9d8f",
    "cold_chain_truck": "#457b9d",
    "dangerous_truck": "#e76f51",
    "large_general": "#f4a261",
}
PRIORITY_COLORS = {2: "#a8dadc", 3: "#457b9d", 4: "#e76f51", 5: "#e63946"}


def plot_task_type_distribution(bundle: dict, path: Path) -> None:
    """任务类型分布饼图"""
    results: list[TaskResult] = bundle["results"]
    counter = Counter(r.task_type for r in results)
    labels = [TASK_TYPE_NAMES.get(TASK_TYPE_CODES.get(k, -1), k) for k in counter.keys()]
    sizes = list(counter.values())
    colors = [COLORS.get(k, "#ccc") for k in counter.keys()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.pie(sizes, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90)
    ax1.set_title("任务类型分布（饼图）")

    bars = ax2.bar(labels, sizes, color=colors, edgecolor="white")
    for bar, sz in zip(bars, sizes):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, str(sz),
                 ha="center", fontsize=10)
    ax2.set_title("任务类型分布（柱状图）")
    ax2.set_ylabel("任务数量")
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_priority_distribution(bundle: dict, path: Path) -> None:
    """任务优先级分布"""
    results: list[TaskResult] = bundle["results"]
    counter = Counter(r.priority for r in results)
    priorities = sorted(counter.keys())
    sizes = [counter[p] for p in priorities]
    colors = [PRIORITY_COLORS.get(p, "#ccc") for p in priorities]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([f"优先级{p}" for p in priorities], sizes, color=colors, edgecolor="white")
    for bar, sz in zip(bars, sizes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, str(sz),
                ha="center", fontsize=11, fontweight="bold")
    ax.set_title("任务优先级分布")
    ax.set_ylabel("任务数量")
    ax.set_ylim(0, max(sizes) * 1.2)
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_task_type_performance(bundle: dict, path: Path) -> None:
    """各任务类型的按时完成率与平均延误"""
    results: list[TaskResult] = bundle["results"]
    types = list(TASK_TYPE_CODES.keys())
    on_time_rates = []
    avg_delays = []
    counts = []
    for tt in types:
        rows = [r for r in results if r.task_type == tt]
        if rows:
            on_time_rates.append(sum(1 for r in rows if r.on_time) / len(rows) * 100)
            avg_delays.append(np.mean([r.timeout_minutes for r in rows]))
            counts.append(len(rows))
        else:
            on_time_rates.append(0)
            avg_delays.append(0)
            counts.append(0)

    labels = [TASK_TYPE_NAMES.get(TASK_TYPE_CODES[t], t) for t in types]
    colors_list = [COLORS.get(t, "#ccc") for t in types]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    bars1 = ax1.bar(labels, on_time_rates, color=colors_list, edgecolor="white")
    for bar, rate, cnt in zip(bars1, on_time_rates, counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{rate:.1f}%\n({cnt}单)", ha="center", fontsize=9)
    ax1.set_title("各任务类型按时完成率")
    ax1.set_ylabel("按时完成率 (%)")
    ax1.set_ylim(0, 105)

    bars2 = ax2.bar(labels, avg_delays, color=colors_list, edgecolor="white")
    for bar, d in zip(bars2, avg_delays):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{d:.1f}min", ha="center", fontsize=9)
    ax2.set_title("各任务类型平均延误")
    ax2.set_ylabel("平均延误 (分钟)")
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_truck_type_performance(bundle: dict, path: Path) -> None:
    """各车型调度性能"""
    trucks: list[Truck] = bundle["trucks"]
    results: list[TaskResult] = bundle["results"]
    truck_types = sorted(set(t.truck_type for t in trucks))
    stats = {}
    for tt in truck_types:
        tt_trucks = [t for t in trucks if t.truck_type == tt]
        tt_results = [r for r in results if r.truck_type == tt]
        stats[tt] = {
            "count": len(tt_trucks),
            "tasks": len(tt_results),
            "total_dist": sum(t.total_distance_km for t in tt_trucks),
            "empty_rate": np.mean([t.empty_rate for t in tt_trucks]) * 100 if tt_trucks else 0,
            "on_time": sum(1 for r in tt_results if r.on_time) / len(tt_results) * 100 if tt_results else 0,
        }

    labels = list(stats.keys())
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width, [stats[t]["tasks"] for t in labels], width,
                   label="完成任务数", color="#2a9d8f", edgecolor="white")
    bars2 = ax.bar(x, [stats[t]["on_time"] for t in labels], width,
                   label="按时完成率(%)", color="#457b9d", edgecolor="white")
    bars3 = ax.bar(x + width, [stats[t]["empty_rate"] for t in labels], width,
                   label="空载率(%)", color="#e76f51", edgecolor="white")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(int(bar.get_height())), ha="center", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{bar.get_height():.1f}%", ha="center", fontsize=9)
    for bar in bars3:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{bar.get_height():.1f}%", ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("各车型调度性能对比")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_daily_task_timeline(bundle: dict, path: Path) -> None:
    """每日任务时间线"""
    results: list[TaskResult] = bundle["results"]
    fig, axes = plt.subplots(7, 1, figsize=(14, 12), sharex=True)
    task_type_colors = {tt: COLORS.get(tt, "#ccc") for tt in TASK_TYPE_CODES}

    for day_idx, day_name in enumerate(DAY_NAMES):
        ax = axes[day_idx]
        day_results = [r for r in results if r.day_name == day_name]
        if not day_results:
            ax.text(0.5, 0.5, "无任务", ha="center", va="center", transform=ax.transAxes)
            ax.set_ylabel(day_name)
            continue
        for r in day_results:
            try:
                accept_h = int(r.accept_time.split(":")[0]) + int(r.accept_time.split(":")[1]) / 60
                start_h = int(r.start_time.split(":")[0]) + int(r.start_time.split(":")[1]) / 60
                end_h = int(r.end_time.split(":")[0]) + int(r.end_time.split(":")[1]) / 60
            except (ValueError, AttributeError):
                continue
            color = task_type_colors.get(r.task_type, "#ccc")
            ax.barh(0, end_h - start_h, left=start_h, height=0.6,
                    color=color, edgecolor="white", alpha=0.85)
            ax.axvline(x=accept_h, color="gray", alpha=0.3, linewidth=0.5)
        ax.set_ylabel(day_name, fontsize=9)
        ax.set_xlim(0, 24)
        ax.grid(axis="x", alpha=0.2)

    axes[-1].set_xlabel("小时 (0-24)")
    fig.suptitle("每日任务执行时间线", fontsize=14)
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_truck_task_distribution(bundle: dict, path: Path) -> None:
    """各卡车任务分布（堆叠柱状图：按时 vs 延误）"""
    trucks: list[Truck] = bundle["trucks"]
    results: list[TaskResult] = bundle["results"]
    labels = [f"T{t.truck_id}\n({t.truck_type})" for t in trucks]
    on_time_counts = []
    late_counts = []
    for t in trucks:
        tr = [r for r in results if r.truck_id == t.truck_id]
        on_time_counts.append(sum(1 for r in tr if r.on_time))
        late_counts.append(sum(1 for r in tr if not r.on_time))

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    ax.bar(x, on_time_counts, color="#2a9d8f", label="按时完成", edgecolor="white")
    ax.bar(x, late_counts, bottom=on_time_counts, color="#e76f51", label="延误", edgecolor="white")
    for i, (ot, lt) in enumerate(zip(on_time_counts, late_counts)):
        if ot + lt > 0:
            ax.text(i, (ot + lt) / 2, f"{ot + lt}单", ha="center", va="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("各卡车完成任务分布")
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_distance_analysis(bundle: dict, path: Path) -> None:
    """距离分析：总距离、空载距离、载货距离"""
    trucks: list[Truck] = bundle["trucks"]
    labels = [f"T{t.truck_id}" for t in trucks]
    total_dist = [t.total_distance_km for t in trucks]
    empty_dist = [t.empty_distance_km for t in trucks]
    loaded_dist = [t.loaded_distance_km for t in trucks]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    width = 0.3
    ax.bar(x - width, total_dist, width, label="总距离", color="#264653", edgecolor="white")
    ax.bar(x, loaded_dist, width, label="载货距离", color="#2a9d8f", edgecolor="white")
    ax.bar(x + width, empty_dist, width, label="空载距离", color="#e76f51", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("距离 (km)")
    ax.set_title("各卡车行驶距离分析")
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_empty_rate_by_truck(bundle: dict, path: Path) -> None:
    """各卡车空载率（水平条形图）"""
    trucks: list[Truck] = bundle["trucks"]
    labels = [f"T{t.truck_id}" for t in trucks]
    rates = [t.empty_rate * 100 for t in trucks]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors_list = ["#2a9d8f" if r < 50 else "#e76f51" for r in rates]
    bars = ax.barh(labels, rates, color=colors_list, edgecolor="white")
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{rate:.1f}%", va="center", fontsize=10)
    ax.set_xlabel("空载率 (%)")
    ax.set_title("各卡车空载率对比")
    ax.set_xlim(0, max(rates) * 1.3 if rates else 100)
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_energy_consumption(bundle: dict, path: Path) -> None:
    """能耗分析"""
    results: list[TaskResult] = bundle["results"]
    trucks: list[Truck] = bundle["trucks"]
    truck_energy = []
    for t in trucks:
        tr = [r for r in results if r.truck_id == t.truck_id]
        total_e = sum(r.energy_used for r in tr)
        truck_energy.append((f"T{t.truck_id}", total_e, t.energy_type))

    labels = [x[0] for x in truck_energy]
    values = [x[1] for x in truck_energy]
    etypes = [x[2] for x in truck_energy]
    colors_list = ["#457b9d" if e == "electric" else "#f4a261" for e in etypes]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors_list, edgecolor="white")
    for bar, v, e in zip(bars, values, etypes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.02,
                f"{v:.1f}\n({e})", ha="center", fontsize=9)
    ax.set_ylabel("能耗")
    ax.set_title("各卡车能耗分析")
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def generate_all_enhanced_figures(bundle: dict, output_dir: str | Path) -> dict[str, Path]:
    """生成全套17张可视化图表"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}

    # 经典8图（调用原有visualization模块）
    from .visualization import (
        plot_nodes, plot_sample_route, plot_truck_empty_rate,
        plot_technical_route, plot_training_curve, plot_daily_on_time,
        plot_truck_task_count, plot_24h_risk,
    )
    paths["nodes"] = out / "nodes_distribution.png"
    plot_nodes(bundle, paths["nodes"])

    paths["sample_route"] = out / "sample_task_route.png"
    if bundle["results"]:
        plot_sample_route(bundle, paths["sample_route"])

    paths["truck_empty_rate"] = out / "truck_weekly_empty_rate.png"
    plot_truck_empty_rate(bundle, paths["truck_empty_rate"])

    paths["technical_route"] = out / "technical_route.png"
    plot_technical_route(paths["technical_route"])

    paths["training_curve"] = out / "deep_learning_accuracy_curve.png"
    plot_training_curve(paths["training_curve"])

    paths["daily_on_time"] = out / "daily_on_time_rate.png"
    plot_daily_on_time(bundle, paths["daily_on_time"])

    paths["truck_tasks"] = out / "truck_task_count.png"
    plot_truck_task_count(bundle["trucks"], paths["truck_tasks"])

    paths["risk_trend"] = out / "system_performance_weather_risk_24h.png"
    plot_24h_risk(bundle, paths["risk_trend"])

    # 新增9张增强图表
    paths["task_type_dist"] = out / "task_type_distribution.png"
    plot_task_type_distribution(bundle, paths["task_type_dist"])

    paths["priority_dist"] = out / "priority_distribution.png"
    plot_priority_distribution(bundle, paths["priority_dist"])

    paths["task_type_perf"] = out / "task_type_performance.png"
    plot_task_type_performance(bundle, paths["task_type_perf"])

    paths["truck_type_perf"] = out / "truck_type_performance.png"
    plot_truck_type_performance(bundle, paths["truck_type_perf"])

    paths["daily_timeline"] = out / "daily_task_timeline.png"
    plot_daily_task_timeline(bundle, paths["daily_timeline"])

    paths["truck_task_dist"] = out / "truck_task_distribution.png"
    plot_truck_task_distribution(bundle, paths["truck_task_dist"])

    paths["distance_analysis"] = out / "distance_analysis.png"
    plot_distance_analysis(bundle, paths["distance_analysis"])

    paths["empty_rate_truck"] = out / "empty_rate_by_truck.png"
    plot_empty_rate_by_truck(bundle, paths["empty_rate_truck"])

    paths["energy_consume"] = out / "energy_consumption.png"
    plot_energy_consumption(bundle, paths["energy_consume"])

    return paths
