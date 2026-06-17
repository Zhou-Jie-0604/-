#!/usr/bin/env python3
"""
天目启航 — 完整300次深度学习训练 + 评估 + 全量输出生成
- DQN训练300轮 (每轮=1天, 18任务)
- PPO训练300轮 (每轮=1天, 18任务)
- 启发式一周基线
- DQN/PPO训练后一周评估
- 17张可视化图表 + 所有报告
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import random
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from collections import Counter

# ── 路径 ──
SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = SCRIPT_DIR.parent   # tianmu_dispatch/ (contains tianmu_dispatch package)
sys.path.insert(0, str(PACKAGE_DIR))

import numpy as np
import matplotlib
matplotlib.use("Agg")

from tianmu_dispatch.config import (
    SimulationConfig, DAY_NAMES, TASK_TYPE_CODES, TASK_TYPE_NAMES,
    TASK_PRIORITY, TASK_TYPE_WEIGHTS, C_FIXED, C_UNIT, C_WAIT, C_DELAY,
    TruckSpec, RewardWeights,
)
from tianmu_dispatch.entities import (
    Task, TaskResult, Truck, WeatherEvent, TruckStatus, Node,
)
from tianmu_dispatch.graph import CompleteDirectedGraph
from tianmu_dispatch.dispatch import DispatchEngine
from tianmu_dispatch.env import CityLogisticsEnv
from tianmu_dispatch.weekly_simulation import WeeklySimulator, save_weekly_outputs
from tianmu_dispatch.dqn import DQNAgent, DQNConfig
from tianmu_dispatch.ppo import PPOAgent, PPOConfig, compute_gae
from tianmu_dispatch.replay import Transition, ReplayBuffer
from tianmu_dispatch.metrics import compute_weekly_metrics, WeeklyMetrics
from tianmu_dispatch.visualization import generate_all_figures
from tianmu_dispatch.enhanced_viz import generate_all_enhanced_figures
from tianmu_dispatch.dl_weather import simulate_training_accuracy, synthetic_weather_series
from tianmu_dispatch.cost_model import vrptw_task_cost
from tianmu_dispatch.dispatch import minute_to_clock


# ═══════════════════════════════════════════════════════════
#  第1部分：DQN训练 (300 episodes, 每天1 episode)
# ═══════════════════════════════════════════════════════════

def train_dqn_300(config: SimulationConfig, save_path: Path) -> tuple[DQNAgent, list[float]]:
    """训练DQN智能体300轮，每轮=1天"""
    env = CityLogisticsEnv(config)
    agent = DQNAgent(env.observation_dim, env.action_dim, seed=config.seed)
    episode_rewards = []
    total_steps = 0

    print("  DQN训练开始: 300轮 | 每轮=1天(18任务)")
    for ep in range(300):
        state = env.reset(seed=config.seed + ep)
        done = False
        ep_reward = 0.0
        while not done:
            mask = env.action_mask()
            action = agent.act(state, mask)
            next_state, reward, done, info = env.step(action)
            next_mask = env.action_mask()
            agent.observe(Transition(state, action, reward, next_state, done, mask, next_mask))
            state = next_state
            ep_reward += reward
            total_steps += 1
        episode_rewards.append(ep_reward)
        if (ep + 1) % 50 == 0:
            avg50 = float(np.mean(episode_rewards[-50:]))
            print(f"  [DQN] Ep {ep+1:3d}/300 | Reward={ep_reward:7.1f} | "
                  f"Avg50={avg50:7.1f} | 完成率={info.get('completion_rate', 0):.1%} | "
                  f"ε={agent.epsilon():.4f}")
        if (ep + 1) % 100 == 0:
            agent.save(str(save_path.parent / f"dqn_ep{ep+1}.pt"))

    agent.save(str(save_path))
    avg_last50 = float(np.mean(episode_rewards[-50:])) if len(episode_rewards) >= 50 else float(np.mean(episode_rewards))
    print(f"  [DQN] 训练完成 | AvgReward_last50={avg_last50:.1f} | 模型保存至 {save_path}")
    return agent, episode_rewards


# ═══════════════════════════════════════════════════════════
#  第2部分：PPO训练 (300 episodes, 每天1 episode)
# ═══════════════════════════════════════════════════════════

def train_ppo_300(config: SimulationConfig, save_path: Path) -> tuple[PPOAgent, list[float]]:
    """训练PPO智能体300轮，每轮=1天"""
    env = CityLogisticsEnv(config)
    ppo_cfg = PPOConfig()
    agent = PPOAgent(env.observation_dim, env.action_dim, ppo_cfg, seed=config.seed)
    episode_rewards = []

    print("  PPO训练开始: 300轮 | 每轮=1天(18任务)")
    for ep in range(300):
        state = env.reset(seed=config.seed + ep)
        done = False
        rollout = {"obs": [], "actions": [], "logp": [], "rewards": [],
                   "values": [], "dones": [], "masks": []}
        ep_reward = 0.0
        while not done:
            mask = env.action_mask()
            action, log_prob, value = agent.act(state, mask)
            next_state, reward, done, info = env.step(action)
            rollout["obs"].append(state)
            rollout["actions"].append(action)
            rollout["logp"].append(log_prob)
            rollout["rewards"].append(reward)
            rollout["values"].append(value)
            rollout["dones"].append(done)
            rollout["masks"].append(mask)
            state = next_state
            ep_reward += reward

        if len(rollout["obs"]) > 0:
            returns, advantages = compute_gae(
                rollout["rewards"], rollout["values"], rollout["dones"],
                ppo_cfg.gamma, ppo_cfg.gae_lambda
            )
            rollout["returns"] = returns
            rollout["advantages"] = advantages
            rollout_np = {
                k: np.array(v, dtype=np.float32 if k != "actions" else np.int64)
                for k, v in rollout.items()
                if k not in ("rewards", "values", "dones")
            }
            agent.update(rollout_np)

        episode_rewards.append(ep_reward)
        if (ep + 1) % 50 == 0:
            avg50 = float(np.mean(episode_rewards[-50:]))
            print(f"  [PPO] Ep {ep+1:3d}/300 | Reward={ep_reward:7.1f} | "
                  f"Avg50={avg50:7.1f} | 完成率={info.get('completion_rate', 0):.1%}")
        if (ep + 1) % 100 == 0:
            agent.save(str(save_path.parent / f"ppo_ep{ep+1}.pt"))

    agent.save(str(save_path))
    avg_last50 = float(np.mean(episode_rewards[-50:])) if len(episode_rewards) >= 50 else float(np.mean(episode_rewards))
    print(f"  [PPO] 训练完成 | AvgReward_last50={avg_last50:.1f} | 模型保存至 {save_path}")
    return agent, episode_rewards


# ═══════════════════════════════════════════════════════════
#  第3部分：DRL周评估器
# ═══════════════════════════════════════════════════════════

class DRLWeeklyEvaluator:
    """使用训练好的DQN/PPO模型进行完整一周(7天)调度评估"""

    def __init__(self, config: SimulationConfig, model_type: str, agent):
        self.config = config
        self.model_type = model_type
        self.agent = agent
        self.rng = random.Random(config.seed)
        self.np_rng = np.random.default_rng(config.seed)
        self.nodes = self._generate_nodes()
        self.graph = CompleteDirectedGraph(self.nodes, config)
        self.dispatcher = DispatchEngine(config, self.graph, self.rng)
        self._base_trucks = self._generate_trucks()

    def _generate_nodes(self) -> list[Node]:
        nodes = [Node(self.config.start_depot, "start_depot",
                      self.config.depot_coord[0], self.config.depot_coord[1])]
        for nid in range(1, self.config.customer_count + 1):
            if nid in self.config.charge_station_ids:
                ntype = "charge_station"
            elif nid in self.config.fuel_station_ids:
                ntype = "fuel_station"
            else:
                ntype = "customer"
            nodes.append(Node(nid, ntype,
                              float(self.rng.uniform(5, 95)),
                              float(self.rng.uniform(5, 95)),
                              service_minutes=self.config.service_minutes_customer))
        nodes.append(Node(self.config.return_depot, "return_depot",
                          self.config.depot_coord[0], self.config.depot_coord[1]))
        return nodes

    def _generate_trucks(self) -> list[Truck]:
        trucks = []
        tid = 0
        for spec in self.config.truck_specs:
            for _ in range(spec.count):
                t = Truck(truck_id=tid, truck_type=spec.truck_type,
                          capacity_kg=spec.capacity_kg, max_energy=spec.max_energy,
                          energy_per_100km=spec.energy_per_100km,
                          speed_kmph=spec.speed_kmph, max_distance_km=spec.max_distance_km,
                          energy_type=spec.energy_type,
                          can_cold_chain=spec.can_cold_chain,
                          can_dangerous=spec.can_dangerous)
                t.reset_daily(self.config.start_depot)
                trucks.append(t)
                tid += 1
        return trucks

    def _generate_day_tasks(self, day: int) -> list[Task]:
        count = self.config.tasks_per_weekend if day >= 5 else self.config.tasks_per_weekday
        tasks = []
        for idx in range(count):
            accept = int(self.np_rng.integers(0, 24 * 60))
            task_type = self._sample_task_type()
            priority = TASK_PRIORITY[task_type]
            width = int(self.np_rng.integers(60, 180))
            window_start = accept + int(self.np_rng.integers(10, 50))
            window_end = min(window_start + width, self.config.day_minutes - 1)
            tasks.append(Task(
                task_id=day * 1000 + idx, day=day,
                accept_minute=accept,
                destination=int(self.np_rng.integers(1, self.config.customer_count + 1)),
                weight_kg=round(float(self.np_rng.uniform(8, min(95, 140))), 2),
                priority=priority, task_type=task_type,
                window_start=window_start, window_end=window_end,
                service_minutes=self.config.service_minutes_customer,
            ))
        return sorted(tasks, key=lambda t: (t.accept_minute, -t.priority))

    def _sample_task_type(self) -> str:
        r = self.rng.random()
        cum = 0.0
        for name, w in TASK_TYPE_WEIGHTS.items():
            cum += w
            if r <= cum:
                return name
        return "normal"

    def _generate_weather_events(self, day: int) -> list[WeatherEvent]:
        events = []
        if self.rng.random() < self.config.extreme_weather_probability:
            start = int(self.np_rng.integers(8 * 60, 18 * 60))
            duration = int(self.np_rng.integers(60, 180))
            events.append(WeatherEvent(day, start,
                          min(start + duration, self.config.day_minutes - 1),
                          self.config.extreme_weather_speed_factor, "暴雨/大风"))
        return events

    def _build_obs(self, visible: list[Task], trucks: list[Truck], time: int,
                    weather_events: list[WeatherEvent]) -> np.ndarray:
        """构建与CityLogisticsEnv._observation()完全一致的状态向量"""
        feat = [time / self.config.day_minutes, len(visible) / self.config.max_visible_tasks]
        if visible:
            t = visible[0]
            feat.extend([t.destination / self.config.return_depot,
                         t.weight_kg / 150.0, t.priority / 5.0,
                         t.window_end / self.config.day_minutes,
                         TASK_TYPE_CODES[t.task_type] / 3.0])
        else:
            feat.extend([0.0] * 5)
        for truck in trucks:
            feat.extend([truck.location / self.config.return_depot,
                         truck.energy / truck.max_energy,
                         float(truck.status == TruckStatus.IDLE),
                         truck.available_minute / self.config.day_minutes,
                         truck.completed_tasks / 20.0])
        weather_flag = float(any(e.start_minute <= time <= e.end_minute for e in weather_events))
        feat.append(weather_flag)
        return np.asarray(feat, dtype=np.float32)

    def _build_mask(self, visible: list[Task], trucks: list[Truck], time: int,
                    node_busy: dict) -> np.ndarray:
        action_dim = len(trucks) * self.config.max_visible_tasks + len(trucks)
        mask = np.zeros(action_dim, dtype=np.float32)
        for slot, task in enumerate(visible[:self.config.max_visible_tasks]):
            for truck in trucks:
                feasible, _ = self._check_feasible(truck, task, time, node_busy)
                if feasible:
                    mask[truck.truck_id * self.config.max_visible_tasks + slot] = 1.0
        for truck in trucks:
            if (truck.status == TruckStatus.IDLE and
                    truck.energy < truck.max_energy * self.config.min_energy_ratio * 1.2):
                mask[len(trucks) * self.config.max_visible_tasks + truck.truck_id] = 1.0
        if mask.sum() == 0:
            mask[-1] = 1.0
        return mask

    def _check_feasible(self, truck: Truck, task: Task, time: int,
                        node_busy: dict) -> tuple[bool, float]:
        if truck.status != TruckStatus.IDLE:
            return False, 0.0
        if truck.available_minute > time:
            return False, 0.0
        if not self.dispatcher.is_feasible(truck, task):
            return False, 0.0
        busy_until = node_busy.get(task.destination, 0)
        conflict = max(0.0, (busy_until - time) * 0.5)
        return True, conflict

    def run(self) -> dict:
        all_results = []
        day_tasks = {}
        day_weather = {}
        trucks = [Truck(
            truck_id=t.truck_id, truck_type=t.truck_type,
            capacity_kg=t.capacity_kg, max_energy=t.max_energy,
            energy_per_100km=t.energy_per_100km,
            speed_kmph=t.speed_kmph, max_distance_km=t.max_distance_km,
            energy_type=t.energy_type,
            can_cold_chain=t.can_cold_chain, can_dangerous=t.can_dangerous,
        ) for t in self._base_trucks]
        for t in trucks:
            t.reset_daily(self.config.start_depot)

        for day in range(self.config.days):
            for truck in trucks:
                truck.reset_daily(self.config.start_depot)
            tasks = self._generate_day_tasks(day)
            weather_events = self._generate_weather_events(day)
            day_tasks[DAY_NAMES[day]] = tasks
            day_weather[DAY_NAMES[day]] = weather_events

            day_results = self._run_day(day, tasks, trucks, weather_events)
            all_results.extend(day_results)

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
            "model_type": self.model_type,
        }

    def _run_day(self, day: int, tasks: list[Task], trucks: list[Truck],
                 weather_events: list[WeatherEvent]) -> list[TaskResult]:
        results = []
        pending = list(tasks)
        time = 0
        node_busy = {n.node_id: 0 for n in self.nodes}

        for _ in range(5000):
            if not pending and time >= self.config.day_minutes:
                break
            for truck in trucks:
                if truck.busy_until <= time:
                    truck.status = TruckStatus.IDLE

            visible = [t for t in pending if t.accept_minute <= time][:self.config.max_visible_tasks]
            if not visible:
                if pending:
                    time = min(t.accept_minute for t in pending)
                    continue
                break

            state = self._build_obs(visible, trucks, time, weather_events)
            mask = self._build_mask(visible, trucks, time, node_busy)

            if self.model_type == "dqn":
                action = self.agent.act(state, mask, greedy=True)
            else:
                action, _, _ = self.agent.act(state, mask, greedy=True)

            max_assign = len(trucks) * self.config.max_visible_tasks
            if action < max_assign:
                truck_idx = action // self.config.max_visible_tasks
                task_slot = action % self.config.max_visible_tasks
                if task_slot < len(visible) and truck_idx < len(trucks):
                    task = visible[task_slot]
                    truck = trucks[truck_idx]
                    if truck.status == TruckStatus.IDLE and truck.available_minute <= time:
                        result = self.dispatcher.execute(task, truck, weather_events)
                        results.append(result)
                        pending = [t for t in pending if t.task_id != task.task_id]
                        node_busy[task.destination] = max(
                            node_busy.get(task.destination, 0), truck.available_minute)

            time += self.config.decision_interval_min

        return results

    @staticmethod
    def _build_daily_logs(results: list[TaskResult]) -> dict[str, list[dict]]:
        logs = {name: [] for name in DAY_NAMES}
        for r in results:
            logs[r.day_name].append({
                "任务编号": r.task_id, "接受时间": r.accept_time,
                "开始时间": r.start_time, "结束时间": r.end_time,
                "时间窗": f"[{r.window_start}, {r.window_end}]",
                "任务类型": r.task_type, "优先级": r.priority,
                "目的节点": r.destination,
                "指派卡车": f"T{r.truck_id}({r.truck_type})",
                "行驶路线": "->".join(map(str, r.route)),
                "是否按时完成": "是" if r.on_time else "否",
                "延误(分钟)": r.timeout_minutes, "VRPTW成本": r.vrptw_cost,
            })
        return logs


# ═══════════════════════════════════════════════════════════
#  第4部分：输出生成
# ═══════════════════════════════════════════════════════════

def save_enhanced_outputs(bundle: dict, output_dir: Path, training_info: dict) -> dict:
    """保存所有输出：CSV/JSON/TXT + 17张可视化图表"""
    results: list[TaskResult] = bundle["results"]
    metrics = bundle["metrics"]
    model_type = bundle.get("model_type", "unknown")

    # ── CSV ──
    csv_path = output_dir / "weekly_task_results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "task_id", "day", "day_name", "accept_time", "start_time", "end_time",
            "window_start", "window_end", "task_type", "task_type_code", "priority",
            "destination", "weight_kg", "truck_id", "truck_type", "route",
            "refuel_station", "refuel_type", "extreme_weather", "weather_delay_minutes",
            "on_time", "timeout_minutes", "wait_minutes", "distance_km",
            "empty_distance_km", "loaded_distance_km", "energy_used", "vrptw_cost", "reward",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for row in results:
            data = {k: getattr(row, k) for k in fieldnames}
            data["route"] = "->".join(map(str, row.route))
            writer.writerow(data)

    # ── JSON ──
    json_path = output_dir / "weekly_task_results.json"
    json_path.write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2),
        encoding="utf-8")

    # ── Summary ──
    summary_path = output_dir / "weekly_summary.json"
    summary_path.write_text(
        json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Daily logs ──
    daily_path = output_dir / "daily_task_logs.json"
    daily_path.write_text(
        json.dumps(bundle["daily_logs"], ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Figures (classic 8 + enhanced 9 = 17) ──
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    # Clear old figures
    for old_fig in figures_dir.glob("*.png"):
        old_fig.unlink()

    fig_paths = generate_all_enhanced_figures(bundle, figures_dir)
    print(f"  生成 {len(fig_paths)} 张图表")

    # ── 综合报告 ──
    report_path = output_dir / "weekly_report.txt"
    lines = [
        "=" * 60,
        f"天目启航 - 调度评估报告 ({model_type.upper()})",
        "=" * 60,
        f"  ★ 完成率:     {metrics.weekly_completion_rate:.2%}",
        f"  ★ 按时率:     {metrics.weekly_on_time_rate:.2%}",
        f"  ★ 空载率:     {metrics.weekly_empty_rate:.2%}",
        f"  ★ VRPTW成本:  {metrics.total_vrptw_cost:.2f}",
        f"  ★ 总距离:     {metrics.total_distance_km:.1f} km",
        f"  ★ 平均延误:   {metrics.avg_timeout_minutes:.1f} min",
        f"  ★ 总任务:     {metrics.total_tasks}",
        "",
        "--- 每日按时完成率 ---",
    ]
    for day_name in DAY_NAMES:
        rate = metrics.daily_on_time_rates.get(day_name, 0.0)
        lines.append(f"  {day_name}: {rate:.1%}")
    lines.extend(["", "--- 各卡车完成数 ---"])
    for t in bundle["trucks"]:
        lines.append(f"  T{t.truck_id} ({t.truck_type}): {t.completed_tasks}单 "
                     f"空载率={t.empty_rate:.1%}")
    report_path.write_text("\n".join(lines), encoding="utf-8")

    # ── 对比报告 ──
    comparison_path = output_dir / "comparison_report.json"
    comparison_data = {
        "model_type": model_type,
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics.to_dict(),
        "training": training_info,
    }
    comparison_path.write_text(
        json.dumps(comparison_data, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "csv": csv_path, "json": json_path, "summary": summary_path,
        "daily": daily_path, "report": report_path, "comparison": comparison_path,
        "figures": fig_paths,
    }


def generate_comparison_report(heuristic_bundle: dict, dqn_bundle: dict | None,
                               ppo_bundle: dict | None, output_dir: Path) -> None:
    """生成三种方法对比报告"""
    rows = []
    for label, bundle in [("启发式(优先级派单)", heuristic_bundle),
                           ("DQN(300轮训练)", dqn_bundle),
                           ("PPO(300轮训练)", ppo_bundle)]:
        if bundle is None:
            continue
        m = bundle["metrics"]
        rows.append({
            "方法": label,
            "总任务": m.total_tasks,
            "完成率": f"{m.weekly_completion_rate:.2%}",
            "按时率": f"{m.weekly_on_time_rate:.2%}",
            "空载率": f"{m.weekly_empty_rate:.2%}",
            "平均延误(min)": f"{m.avg_timeout_minutes:.1f}",
            "总距离(km)": f"{m.total_distance_km:.1f}",
            "VRPTW成本(元)": f"{m.total_vrptw_cost:.0f}",
        })

    # TXT
    txt_path = output_dir / "comparison_table.txt"
    lines = ["=" * 80, "  天目启航 — 三种调度方法对比", "=" * 80, ""]
    if rows:
        headers = list(rows[0].keys())
        col_w = {h: max(len(h), max(len(str(r[h])) for r in rows)) + 2 for h in headers}
        header_line = "  " + "".join(f"{h:{col_w[h]}}" for h in headers)
        lines.append(header_line)
        lines.append("  " + "-" * sum(col_w.values()))
        for row in rows:
            lines.append("  " + "".join(f"{str(row[h]):{col_w[h]}}" for h in headers))
    lines.append("")
    lines.append("=" * 80)
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    # CSV
    csv_path = output_dir / "comparison_report.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    # JSON
    json_path = output_dir / "comparison_report.json"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


# ═══════════════════════════════════════════════════════════
#  主流程
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="天目启航 — 完整300次DL训练 + 评估 + 输出")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--skip-training", action="store_true", help="跳过训练(使用已有模型)")
    parser.add_argument("--dqn-only", action="store_true", help="只训练/评估DQN")
    parser.add_argument("--ppo-only", action="store_true", help="只训练/评估PPO")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else PACKAGE_DIR / "outputs"
    models_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    print("=" * 65)
    print("  天目启航 — 300次深度学习完整管道")
    print(f"  启动: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  输出: {output_dir}")
    print("=" * 65)

    config = SimulationConfig(seed=args.seed)
    do_dqn = not args.ppo_only
    do_ppo = not args.dqn_only

    # ── Step 1: DQN训练 ──
    dqn_agent = None
    dqn_rewards = None
    dqn_model_path = models_dir / "dqn.pt"
    if do_dqn:
        if not args.skip_training:
            print("\n[1/5] DQN训练 (300轮)...")
            dqn_agent, dqn_rewards = train_dqn_300(config, dqn_model_path)
        else:
            print("\n[1/5] 跳过DQN训练，加载已有模型...")
            dqn_agent = DQNAgent(128, config.truck_count * config.max_visible_tasks + config.truck_count, seed=config.seed)
            if dqn_model_path.exists():
                dqn_agent.load(str(dqn_model_path))
                print(f"  DQN模型加载成功: {dqn_model_path}")

    # ── Step 2: PPO训练 ──
    ppo_agent = None
    ppo_rewards = None
    ppo_model_path = models_dir / "ppo.pt"
    if do_ppo:
        if not args.skip_training:
            print("\n[2/5] PPO训练 (300轮)...")
            ppo_agent, ppo_rewards = train_ppo_300(config, ppo_model_path)
        else:
            print("\n[2/5] 跳过PPO训练，加载已有模型...")
            ppo_agent = PPOAgent(128, config.truck_count * config.max_visible_tasks + config.truck_count, PPOConfig(), seed=config.seed)
            if ppo_model_path.exists():
                ppo_agent.load(str(ppo_model_path))
                print(f"  PPO模型加载成功: {ppo_model_path}")

    # ── Step 3: 启发式基线 ──
    print("\n[3/5] 启发式一周基线评估...")
    heuristic_sim = WeeklySimulator(config)
    heuristic_bundle = heuristic_sim.run()
    h_metrics = compute_weekly_metrics(heuristic_bundle["results"], heuristic_bundle["trucks"])
    heuristic_bundle["metrics"] = h_metrics
    print(f"  启发式 → 完成率={h_metrics.weekly_completion_rate:.1%} "
          f"按时率={h_metrics.weekly_on_time_rate:.1%} "
          f"空载率={h_metrics.weekly_empty_rate:.1%}")

    # ── Step 4: DRL评估 ──
    dqn_bundle = None
    ppo_bundle = None

    if do_dqn and dqn_agent is not None:
        print("\n[4/5] DQN一周评估...")
        evaluator = DRLWeeklyEvaluator(config, "dqn", dqn_agent)
        dqn_bundle = evaluator.run()
        dqn_m = dqn_bundle["metrics"]
        print(f"  DQN → 完成率={dqn_m.weekly_completion_rate:.1%} "
              f"按时率={dqn_m.weekly_on_time_rate:.1%} "
              f"空载率={dqn_m.weekly_empty_rate:.1%}")

        dqn_out = output_dir / "drl_dqn"
        dqn_out.mkdir(parents=True, exist_ok=True)
        training_info_dqn = {"episodes": 300, "final_avg_reward_last50":
                             float(np.mean(dqn_rewards[-50:])) if dqn_rewards and len(dqn_rewards) >= 50 else None}
        save_enhanced_outputs(dqn_bundle, dqn_out, training_info_dqn)
        print(f"  DQN输出 → {dqn_out}")

    if do_ppo and ppo_agent is not None:
        print("\n[5/5] PPO一周评估...")
        evaluator = DRLWeeklyEvaluator(config, "ppo", ppo_agent)
        ppo_bundle = evaluator.run()
        ppo_m = ppo_bundle["metrics"]
        print(f"  PPO → 完成率={ppo_m.weekly_completion_rate:.1%} "
              f"按时率={ppo_m.weekly_on_time_rate:.1%} "
              f"空载率={ppo_m.weekly_empty_rate:.1%}")

        ppo_out = output_dir / "drl_ppo"
        ppo_out.mkdir(parents=True, exist_ok=True)
        training_info_ppo = {"episodes": 300, "final_avg_reward_last50":
                             float(np.mean(ppo_rewards[-50:])) if ppo_rewards and len(ppo_rewards) >= 50 else None}
        save_enhanced_outputs(ppo_bundle, ppo_out, training_info_ppo)
        print(f"  PPO输出 → {ppo_out}")

    # ── 保存启发式输出 ──
    heuristic_out = output_dir / "heuristic"
    heuristic_out.mkdir(parents=True, exist_ok=True)
    save_enhanced_outputs(heuristic_bundle, heuristic_out, {"method": "priority_dispatch"})
    print(f"  启发式输出 → {heuristic_out}")

    # ── 三种方法对比 ──
    print("\n  生成对比报告...")
    generate_comparison_report(heuristic_bundle, dqn_bundle, ppo_bundle, output_dir)

    # ── 综合报告 ──
    report_path = output_dir / "comprehensive_report.txt"
    lines = [
        "=" * 70,
        "  天目启航 — 300次深度学习训练综合报告",
        f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 70,
        "",
        "【训练设置】",
        "  DQN: 300 episodes (每episode = 1天, 18个任务)",
        "  PPO: 300 episodes (每episode = 1天, 18个任务)",
        f"  任务类型权重: normal=0.62 cold_chain=0.16 dangerous=0.12 emergency=0.10",
        f"  卡车: 5辆 (general×2, cold_chain×1, dangerous×1, large_general×1)",
        f"  极端天气概率: 16%  高峰减速: 82%  极端天气减速: 68%",
        "",
        "【一周评估对比 (7天, 114任务)】",
        "",
    ]

    for label, bundle in [("启发式(优先级派单)", heuristic_bundle),
                           ("DQN(300轮训练)", dqn_bundle),
                           ("PPO(300轮训练)", ppo_bundle)]:
        if bundle is None:
            continue
        m = bundle["metrics"]
        lines.append(f"--- {label} ---")
        lines.append(f"  完成率:     {m.weekly_completion_rate:.2%}")
        lines.append(f"  按时完成率: {m.weekly_on_time_rate:.2%}")
        lines.append(f"  空载率:     {m.weekly_empty_rate:.2%}")
        lines.append(f"  平均延误:   {m.avg_timeout_minutes:.1f} min")
        lines.append(f"  总距离:     {m.total_distance_km:.1f} km")
        lines.append(f"  VRPTW成本:  {m.total_vrptw_cost:.2f} 元")
        lines.append("")

    elapsed = time.time() - t_start
    lines.append(f"总耗时: {elapsed/60:.1f} 分钟")
    lines.append("=" * 70)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  综合报告 → {report_path}")

    print(f"\n{'='*65}")
    print(f"  全部完成! 总耗时: {elapsed/60:.1f} 分钟")
    print(f"  输出目录: {output_dir}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
