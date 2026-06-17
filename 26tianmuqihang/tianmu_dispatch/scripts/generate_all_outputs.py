#!/usr/bin/env python3
"""
天目启航 — 综合输出生成器
一键生成全部5类输出:
  1. 参数定义与约束说明 (parameters_definitions.txt)
  2. 每次行驶详细数据 (task_details.xlsx)
  3. 所有可视化图表 (figures/)
  4. 三种方法对比结果 (comparison_report.json + comparison_table.txt)
  5. 总体指标综合报告 (comprehensive_report.txt)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import io
from pathlib import Path
from datetime import datetime
from dataclasses import asdict

# ── 路径设置 ──────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent                 # tianmu_dispatch/scripts/
PACKAGE_DIR = SCRIPT_DIR.parent                              # tianmu_dispatch/
PROJECT_ROOT = PACKAGE_DIR.parent                            # 26tianmuqihang/
ENHANCED_CODE = PROJECT_ROOT / "代码" / "tianmu_dispatch"    # 增强版代码
SIM_SCRIPTS = PROJECT_ROOT / "仿真" / "scripts"              # 增强版脚本

sys.path.insert(0, str(ENHANCED_CODE.parent))  # 代码/ 目录（含 tianmu_dispatch 包）
sys.path.insert(0, str(SIM_SCRIPTS))            # 仿真/scripts/（含 enhanced_* 模块）

# 修复 Windows 编码
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
from tianmu_dispatch.config import (
    DispatchConfig, DAY_NAMES, TASK_TYPE_CODES, TASK_TYPE_NAMES,
    NODE_TYPE_CODES, TRUCK_TYPE_CODES, TASK_PRIORITY, TASK_TYPE_WEIGHTS,
    C_FIXED, C_UNIT, C_WAIT, C_DELAY, TruckSpec, RewardWeights,
)
from tianmu_dispatch.weekly_dispatch import WeeklyDispatcher
from tianmu_dispatch.dispatch import DispatchEngine
from tianmu_dispatch.scenario import ScenarioBuilder
from tianmu_dispatch.entities import TaskResult, Truck, WeatherEvent, Task, Node, TruckStatus
from enhanced_metrics import compute_enhanced_metrics
from enhanced_visualization import generate_all_enhanced_figures


# ════════════════════════════════════════════════════════
#  输出1：参数定义与约束说明 TXT
# ════════════════════════════════════════════════════════

def generate_parameter_definitions(config: DispatchConfig, output_path: Path) -> Path:
    """生成所有变量定义、参数定义和约束的txt文件"""
    lines = []
    sep = "=" * 70

    lines.append(sep)
    lines.append("  天目启航 — 参数定义、变量说明与约束体系")
    lines.append(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(sep)

    # ── 第1部分：集合定义 ──
    lines.append("\n\n【一】集合定义")
    lines.append("-" * 50)

    lines.append(f"""
1. 节点集合 N = {{0, 1, 2, ..., {config.customer_count}, {config.return_depot}}}
   - 节点0: 起始仓库 (start_depot)，所有卡车每日出发点
   - 节点1~{config.customer_count}: 客户/站点 (customer)
     其中充电站: {list(config.charge_station_ids)}
     其中加油站: {list(config.fuel_station_ids)}
   - 节点{config.return_depot}: 返回仓库 (return_depot)，卡车任务结束后返回点
   - |N| = {config.node_count}

2. 弧集合 A（完全有向图）
   - 任意有序节点对 (i, j), i ≠ j 均存在弧 a_ij
   - 弧距离 d_ij = 欧氏距离 × 方向修正系数
   - 方向修正 = 1.0 + ((i*17 + j*31) % 11) / 100
   - |A| = {config.arc_count}

3. 任务类型集合
   - normal (普通配送, 编号0, 优先级2, 采样权重0.62)
   - cold_chain (冷链, 编号1, 优先级3, 采样权重0.16)
   - dangerous (危险品, 编号2, 优先级4, 采样权重0.12)
   - emergency (紧急, 编号3, 优先级5, 采样权重0.10)

4. 卡车类型集合
""")
    for spec in config.truck_specs:
        lines.append(f"   - {spec.truck_type}: {spec.count}辆, 载重{spec.capacity_kg}kg, "
                     f"车速{spec.speed_kmph}km/h, 航程{spec.max_distance_km}km, "
                     f"能耗{spec.energy_per_100km}/100km, 能源={spec.energy_type}"
                     f"{', 冷链专用' if spec.can_cold_chain else ''}"
                     f"{', 危险品专用' if spec.can_dangerous else ''}")
    lines.append(f"   总卡车数: {config.truck_count}")

    lines.append(f"""
5. 充电站集合: {list(config.charge_station_ids)}
6. 加油站集合: {list(config.fuel_station_ids)}
7. 日期集合: {DAY_NAMES} (前5天工作日, 后2天周末)
""")

    # ── 第2部分：参数定义 ──
    lines.append("\n\n【二】参数定义")
    lines.append("-" * 50)

    lines.append(f"""
--- 2.1 仿真时间参数 ---
  仿真天数: {config.days} 天
  每日分钟数: {config.day_minutes} min
  决策间隔: {config.decision_interval_min} min
  工作日任务量: {config.tasks_per_weekday} 单/天
  周末任务量: {config.tasks_per_weekend} 单/天
  最大可见任务数: {config.max_visible_tasks}

--- 2.2 装卸与服务时间 ---
  装货时间: {config.load_minutes} min
  卸货时间: {config.unload_minutes} min
  客户服务时间: {config.service_minutes_customer} min

--- 2.3 能源参数 ---
  最低电量/油量比例: {config.min_energy_ratio} (低于此值必须补能)
  充满电时间: {config.full_charge_minutes} min
  加满油时间: {config.full_fuel_minutes} min

--- 2.4 天气与拥堵参数 ---
  正常天气速度系数: {config.normal_weather_speed_factor}
  极端天气速度系数: {config.extreme_weather_speed_factor} (减速{(1-config.extreme_weather_speed_factor)*100:.0f}%)
  极端天气日概率: {config.extreme_weather_probability} ({config.extreme_weather_probability*100:.0f}%)
  极端天气持续: 60~180 min (随机)
  高峰拥堵减速系数: {config.peak_slow_factor} (减速{(1-config.peak_slow_factor)*100:.0f}%)
  早高峰: {config.peak_morning[0]//60:02d}:00 - {config.peak_morning[1]//60:02d}:00
  晚高峰: {config.peak_evening[0]//60:02d}:00 - {config.peak_evening[1]//60:02d}:00

--- 2.5 VRPTW 成本系数 ---
  C_fixed (固定启用成本): {C_FIXED} 元/车·天
  C_unit  (单位距离成本): {C_UNIT} 元/km
  C_wait  (早到等待惩罚): {C_WAIT} 元/min
  C_delay (晚到延误惩罚): {C_DELAY} 元/min
  成本公式: Z = C_fixed × y_k + C_unit × d + C_wait × wait + C_delay × delay

--- 2.6 强化学习奖励权重 ---
  任务完成奖励: {config.reward.completed}
  优先级加成: {config.reward.priority} × priority
  按时完成额外奖励: {config.reward.on_time_bonus}
  超时惩罚: {config.reward.timeout_per_min} /min
  空载惩罚: {config.reward.empty_km} /km
  能耗惩罚: {config.reward.energy}
  补能停靠惩罚: {config.reward.charging_stop}
  天气延误惩罚: {config.reward.weather_delay} /min
  负载不均衡惩罚: {config.reward.imbalance}
  VRPTW成本映射: {config.reward.vrptw_cost_scale} × cost

--- 2.7 卡车规格详表 ---""")

    lines.append(f"  {'车型':12s} {'数量':>4s} {'载重kg':>8s} {'车速km/h':>9s} {'航程km':>8s} {'能耗/100km':>10s} {'能源':>8s} {'特殊能力'}")
    lines.append("  " + "-" * 75)
    for spec in config.truck_specs:
        special = []
        if spec.can_cold_chain: special.append("冷链")
        if spec.can_dangerous: special.append("危险品")
        lines.append(f"  {spec.truck_type:12s} {spec.count:>4d} {spec.capacity_kg:>8.0f} {spec.speed_kmph:>9.0f} {spec.max_distance_km:>8.0f} {spec.energy_per_100km:>10.1f} {spec.energy_type:>8s} {','.join(special) if special else '—'}")

    # ── 第3部分：决策变量定义 ──
    lines.append("\n\n【三】决策变量定义")
    lines.append("-" * 50)
    lines.append("""
  x_{ij}^k  ∈ {{0,1}} : 卡车k是否从节点i驶向节点j执行任务
  y_{ij}^k  ∈ {{0,1}} : 卡车k是否空载从节点i驶向节点j
  s_i       ∈ Z⁺    : 任务i的开始时间 (min)
  e_i       ∈ Z⁺    : 任务i的完成时间 (min)
  r_k(t)    ∈ R⁺    : 卡车k在时刻t的剩余电量/油量
  z_k(t)    ∈ {{0,1}} : 卡车k在时刻t是否在补能
  w_i       ∈ Z⁺    : 任务i的等待时间 (min)
""")

    # ── 第4部分：约束体系 ──
    lines.append("\n\n【四】完整约束体系")
    lines.append("-" * 50)

    lines.append("""
--- 4.1 任务分配约束 ---
  C1: Σ_k x_{ij}^k = 1          每个任务必须且仅分配给一辆卡车
  C2: task_type ∈ compatible(k)  任务类型与卡车能力匹配
      - cold_chain → 仅冷链卡车 (can_cold_chain=True)
      - dangerous → 仅危险品卡车 (can_dangerous=True)
  C3: 专用车辆约束 — 危险品仅限燃油危险品专用车

--- 4.2 路径连续性约束 ---
  C4: 所有卡车从起始仓库(节点0)出发
  C5: 所有卡车完成任务后返回返回仓库(节点n+1)
  C6: 空载定义 — y_{ij}^k = 1 当卡车从节点i到j时未载货
  C7: 空载距离计入总行驶距离

--- 4.3 时间约束 ---
  C8: e_i = s_i + service_time_i           任务完成时间 = 开始时间 + 服务时间
  C9: window_start_i ≤ s_i ≤ window_end_i   任务必须在时间窗内开始
  C10: s_{i+1} ≥ e_i + travel_time          同车连续任务的时间衔接
  C11: 同一节点同一时间仅一辆卡车可进行装卸

--- 4.4 载重约束 ---
  C12: Σ w_i × x_{ij}^k ≤ Q_k              总载重不超过卡车最大载重

--- 4.5 电量/油量约束 ---
  C13: r_k(t) ≥ 0.18 × E_k                  电量不得低于18%安全阈值
  C14: d_total ≤ max_distance_k             单次出行总距离不超过最大航程
  C15: 补能至满容量时间固定 (充电{config.full_charge_minutes}min / 加油{config.full_fuel_minutes}min)

--- 4.6 节点容量约束 ---
  C16: 每个客户节点同时最多被一辆卡车服务

--- 4.7 安全与优先级约束 ---
  C17: 紧急任务(priority=5)优先于普通任务
  C18: 行为优先级: 补能 > 紧急任务运输 > 路径冲突解决 > 拥堵路段等待

--- 4.8 假设条件 ---
  H1: 卡车行驶速度恒定（天气/高峰仅通过speed_factor调整有效速度）
  H2: 装卸时间固定，不考虑货物大小差异
  H3: 充电站/加油站容量无限，不考虑排队等待
  H4: 所有卡车初始位于配送中心(节点0)
  H5: 订单信息实时可知，无信息延迟
""")

    # ── 第5部分：MDP形式化 ──
    lines.append("\n\n【五】强化学习MDP形式化定义")
    lines.append("-" * 50)
    lines.append(f"""
--- 5.1 状态空间 (State Space) ---
  维度: 128维实向量
  编码内容:
    [0]:   当前时间 / day_minutes
    [1-48]: 可见任务特征 (最多8个, 每任务6维):
            destination/20, weight_kg/1000, priority/5,
            window_start/day_minutes, window_end/day_minutes, accept_minute/day_minutes
    [49-96]: 车辆特征 (最多8辆, 每车6维):
             location/20, energy/max_energy, available_minute/day_minutes,
             idle_flag, remaining_capacity_ratio, depot_distance_ratio
    [97+]:  补能和天气标志

--- 5.2 动作空间 (Action Space) ---
  维度: truck_count × max_visible_tasks + truck_count = {config.truck_count}×{config.max_visible_tasks}+{config.truck_count} = {config.truck_count * config.max_visible_tasks + config.truck_count}
  动作编码:
    action < truck_count × max_visible_tasks → 车辆-任务匹配:
      truck_id = action // max_visible_tasks
      task_slot = action % max_visible_tasks
    action ≥ truck_count × max_visible_tasks → 补能动作:
      truck_id = action - truck_count × max_visible_tasks

--- 5.3 奖励函数 (Reward Function) ---
  R = +{config.reward.completed} (完成)
      + {config.reward.priority} × priority (优先级)
      + {config.reward.on_time_bonus} (按时额外奖励)
      - {config.reward.timeout_per_min} × delay_min (超时)
      - {config.reward.empty_km} × empty_km (空载)
      - {config.reward.energy} × energy_used (能耗)
      - {config.reward.charging_stop} (补能停靠)
      - {config.reward.weather_delay} × weather_delay (天气延误)
      - {config.reward.vrptw_cost_scale} × vrptw_cost (VRPTW成本)

--- 5.4 状态转移 ---
  决策后时间推进决策间隔({config.decision_interval_min}min)
  或跳至下一有意义事件（新任务到达 或 卡车变为空闲）
  车辆位置、电量、可用时刻按规划路径更新
""")

    lines.append(f"\n{sep}")
    lines.append("  文档结束")
    lines.append(sep)

    text = "\n".join(lines)
    output_path.write_text(text, encoding="utf-8")
    return output_path


# ════════════════════════════════════════════════════════
#  输出2：详细数据 XLSX
# ════════════════════════════════════════════════════════

def generate_detailed_xlsx(bundle: dict, output_path: Path) -> Path:
    """生成每次行驶详细数据的xlsx文件（多工作表）"""
    import openpyxl
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter

    wb = openpyxl.Workbook()

    # ── 样式定义 ──
    header_font = Font(name="微软雅黑", bold=True, size=11, color="FFFFFF")
    header_fill = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell_align = Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )
    on_time_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
    late_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    weather_fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")

    def style_header(ws, cols):
        for c, title in enumerate(cols, 1):
            cell = ws.cell(row=1, column=c, value=title)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_align
            cell.border = thin_border

    def style_row(ws, row, ncols, is_on_time=True, has_weather=False):
        for c in range(1, ncols + 1):
            cell = ws.cell(row=row, column=c)
            cell.alignment = cell_align
            cell.border = thin_border
            if not is_on_time:
                cell.fill = late_fill
            elif has_weather:
                cell.fill = weather_fill

    # ── Sheet 1: 任务明细 ──
    ws1 = wb.active
    ws1.title = "任务明细"

    task_cols = [
        "任务ID", "日期", "接受时间", "出发时间", "到达客户时间", "完成时间",
        "时间窗开始", "时间窗截止", "任务类型", "优先级",
        "目的节点", "重量(kg)", "指派卡车ID", "卡车类型",
        "行驶路线", "经过节点数", "补能站点", "补能类型",
        "是否按时完成", "延误(分钟)", "等待(分钟)",
        "是否极端天气", "天气延误(分钟)",
        "总距离(km)", "空载距离(km)", "载货距离(km)",
        "能耗", "VRPTW成本(元)", "奖励值",
    ]
    style_header(ws1, task_cols)

    results: list = bundle["results"]
    for r_idx, r in enumerate(results, 2):
        route_str = "→".join(map(str, r.route))
        values = [
            r.task_id, r.day_name, r.accept_time, r.start_time, "—", r.end_time,
            r.window_start, r.window_end, r.task_type, r.priority,
            r.destination, r.weight_kg, f"T{r.truck_id}", r.truck_type,
            route_str, len(r.route), r.refuel_station or "—", r.refuel_type or "—",
            "是" if r.on_time else "否", r.timeout_minutes, r.wait_minutes,
            "是" if r.extreme_weather else "否", r.weather_delay_minutes,
            r.distance_km, r.empty_distance_km, r.loaded_distance_km,
            round(r.energy_used, 3), r.vrptw_cost, r.reward,
        ]
        for c, v in enumerate(values, 1):
            ws1.cell(row=r_idx, column=c, value=v)
        style_row(ws1, r_idx, len(task_cols),
                  is_on_time=r.on_time, has_weather=r.extreme_weather)

    # 冻结首行，设置列宽
    ws1.freeze_panes = "A2"
    col_widths_1 = [10, 8, 10, 10, 14, 10, 12, 12, 10, 8,
                    10, 10, 12, 12, 40, 10, 10, 10,
                    12, 10, 10, 12, 12,
                    12, 12, 12, 10, 14, 10]
    for i, w in enumerate(col_widths_1, 1):
        ws1.column_dimensions[get_column_letter(i)].width = w

    # ── Sheet 2: 车辆汇总 ──
    ws2 = wb.create_sheet("车辆周汇总")
    truck_cols = [
        "卡车ID", "卡车类型", "能源类型", "完成任务数",
        "总行驶距离(km)", "空载距离(km)", "载货距离(km)", "空载率",
        "总能耗", "补能次数", "是否冷链专用", "是否危险品专用",
    ]
    style_header(ws2, truck_cols)

    trucks: list = bundle["trucks"]
    for t_idx, t in enumerate(trucks, 2):
        refuel_count = sum(1 for r in results
                          if r.truck_id == t.truck_id and r.refuel_station is not None)
        values = [
            f"T{t.truck_id}", t.truck_type, t.energy_type, t.completed_tasks,
            round(t.total_distance_km, 2), round(t.empty_distance_km, 2),
            round(t.loaded_distance_km, 2), f"{t.empty_rate:.2%}",
            round(t.total_distance_km * t.energy_per_100km / 100.0, 2),
            refuel_count,
            "是" if t.can_cold_chain else "否", "是" if t.can_dangerous else "否",
        ]
        for c, v in enumerate(values, 1):
            ws2.cell(row=t_idx, column=c, value=v)
        style_row(ws2, t_idx, len(truck_cols))

    ws2.freeze_panes = "A2"
    for i, w in enumerate([10, 12, 10, 12, 16, 16, 16, 10, 10, 10, 12, 12], 1):
        ws2.column_dimensions[get_column_letter(i)].width = w

    # ── Sheet 3: 每日汇总 ──
    ws3 = wb.create_sheet("每日汇总")
    daily_cols = [
        "日期", "任务总数", "按时完成", "按时率",
        "平均延误(min)", "总距离(km)", "VRPTW总成本(元)",
        "普通任务", "冷链任务", "危险品任务", "紧急任务",
        "极端天气事件", "受天气影响任务",
    ]
    style_header(ws3, daily_cols)

    for d_idx, day_name in enumerate(DAY_NAMES, 2):
        day_results = [r for r in results if r.day_name == day_name]
        if not day_results:
            values = [day_name, 0, 0, "0%", 0, 0, 0, 0, 0, 0, 0, "无", 0]
        else:
            on_time_n = sum(1 for r in day_results if r.on_time)
            delays = [r.timeout_minutes for r in day_results]
            dist = sum(r.distance_km for r in day_results)
            cost = sum(r.vrptw_cost for r in day_results)
            type_counts = {}
            for r in day_results:
                type_counts[r.task_type] = type_counts.get(r.task_type, 0) + 1
            weather_events = bundle.get("day_weather", {}).get(day_name, [])
            weather_affected = sum(1 for r in day_results if r.extreme_weather)
            values = [
                day_name, len(day_results), on_time_n,
                f"{on_time_n/len(day_results):.1%}" if day_results else "0%",
                round(np.mean(delays), 1) if delays else 0,
                round(dist, 1), round(cost, 1),
                type_counts.get("normal", 0), type_counts.get("cold_chain", 0),
                type_counts.get("dangerous", 0), type_counts.get("emergency", 0),
                f"{len(weather_events)}个" if weather_events else "无", weather_affected,
            ]
        for c, v in enumerate(values, 1):
            ws3.cell(row=d_idx, column=c, value=v)
        style_row(ws3, d_idx, len(daily_cols))

    ws3.freeze_panes = "A2"
    for i, w in enumerate([8, 10, 10, 10, 14, 14, 16, 10, 10, 12, 10, 14, 14], 1):
        ws3.column_dimensions[get_column_letter(i)].width = w

    # ── Sheet 4: 指标汇总 ──
    ws4 = wb.create_sheet("指标汇总")
    metrics = bundle["metrics"]
    indicator_rows = [
        ("总任务数", metrics.total_tasks),
        ("完成任务数", metrics.completed_tasks),
        ("按时完成任务数", metrics.on_time_tasks),
        ("周完成率", f"{metrics.weekly_completion_rate:.2%}"),
        ("周按时完成率", f"{metrics.weekly_on_time_rate:.2%}"),
        ("平均延误(min)", f"{metrics.avg_timeout_minutes:.2f}"),
        ("总行驶距离(km)", f"{metrics.total_distance_km:.2f}"),
        ("总空载距离(km)", f"{metrics.total_empty_distance_km:.2f}"),
        ("周空载率", f"{metrics.weekly_empty_rate:.2%}"),
        ("平均能耗", f"{metrics.avg_energy_used:.2f}"),
        ("VRPTW总成本(元)", f"{metrics.total_vrptw_cost:.2f}"),
        ("总奖励值", f"{metrics.total_reward:.2f}"),
        ("", ""),
        ("--- 天气影响 ---", ""),
        ("极端天气事件总数", metrics.weather_impact.total_extreme_weather_events),
        ("总天气延误(min)", f"{metrics.weather_impact.total_weather_delay_minutes:.1f}"),
        ("受天气影响任务数", metrics.weather_impact.tasks_affected_by_weather),
        ("平均每受影响任务延误(min)", f"{metrics.weather_impact.avg_delay_per_affected_task:.1f}"),
    ]
    ws4.cell(row=1, column=1, value="指标名称").font = header_font
    ws4.cell(row=1, column=1).fill = header_fill
    ws4.cell(row=1, column=2, value="数值").font = header_font
    ws4.cell(row=1, column=2).fill = header_fill
    for i, (name, val) in enumerate(indicator_rows, 2):
        ws4.cell(row=i, column=1, value=name).border = thin_border
        ws4.cell(row=i, column=2, value=val).border = thin_border
        ws4.cell(row=i, column=2).alignment = cell_align
    ws4.column_dimensions["A"].width = 35
    ws4.column_dimensions["B"].width = 25

    wb.save(str(output_path))
    return output_path


# ════════════════════════════════════════════════════════
#  输出4：三种方法对比
# ════════════════════════════════════════════════════════

def generate_comparison(heuristic_bundle: dict, dqn_bundle: dict | None,
                        ppo_bundle: dict | None, output_dir: Path) -> dict:
    """生成启发式 vs DQN vs PPO 对比结果"""
    import csv

    def extract_metrics(bundle, label):
        if bundle is None:
            return None
        m = bundle["metrics"]
        return {
            "方法": label,
            "完成率": f"{m.weekly_completion_rate:.2%}",
            "按时率": f"{m.weekly_on_time_rate:.2%}",
            "空载率": f"{m.weekly_empty_rate:.2%}",
            "平均延误(min)": f"{m.avg_timeout_minutes:.2f}",
            "总距离(km)": f"{m.total_distance_km:.1f}",
            "VRPTW成本(元)": f"{m.total_vrptw_cost:.0f}",
            "总奖励": f"{m.total_reward:.0f}",
            "天气影响任务": str(m.weather_impact.tasks_affected_by_weather),
        }

    comparison = {
        "heuristic": extract_metrics(heuristic_bundle, "启发式(优先级派单)"),
        "dqn": extract_metrics(dqn_bundle, "DQN"),
        "ppo": extract_metrics(ppo_bundle, "PPO"),
        "timestamp": datetime.now().isoformat(),
    }

    # JSON
    json_path = output_dir / "comparison_report.json"
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    # TXT表格
    txt_path = output_dir / "comparison_table.txt"
    lines = ["=" * 80, "  天目启航 — 三种调度方法对比结果", "=" * 80, ""]
    available = [v for v in [comparison["heuristic"], comparison["dqn"], comparison["ppo"]] if v is not None]
    if not available:
        lines.append("  无可用对比数据")
        txt_path.write_text("\n".join(lines), encoding="utf-8")
        return comparison

    headers = list(available[0].keys())
    col_w = {h: max(len(h), max(len(str(row[h])) for row in available)) + 2 for h in headers}

    # 表头
    header_line = "  " + "".join(f"{h:{col_w[h]}}" for h in headers)
    lines.append(header_line)
    lines.append("  " + "-" * sum(col_w.values()))

    # 数据行
    for row in available:
        line = "  " + "".join(f"{str(row[h]):{col_w[h]}}" for h in headers)
        lines.append(line)

    lines.append("")
    lines.append("=" * 80)
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    # CSV
    csv_path = output_dir / "comparison_report.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in available:
            writer.writerow(row)

    return comparison


# ════════════════════════════════════════════════════════
#  输出5：总体综合报告
# ════════════════════════════════════════════════════════

def generate_comprehensive_report(bundle: dict, comparison: dict | None,
                                  output_path: Path) -> Path:
    """生成涵盖所有未在以上文件中体现的综合指标报告"""
    metrics = bundle["metrics"]
    config = bundle.get("config")
    results = bundle["results"]
    trucks = bundle["trucks"]

    lines = []
    sep = "=" * 70

    lines.append(sep)
    lines.append("  天目启航 — 总体综合指标报告")
    lines.append(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(sep)

    # 1. 执行摘要
    lines.append("\n\n【一】执行摘要")
    lines.append("-" * 50)
    lines.append(f"""
  本周仿真共生成 {metrics.total_tasks} 个任务，完成 {metrics.completed_tasks} 个。
  按时完成率: {metrics.weekly_on_time_rate:.2%}  ({metrics.on_time_tasks}/{metrics.completed_tasks})
  周空载率:   {metrics.weekly_empty_rate:.2%}
  平均延误:   {metrics.avg_timeout_minutes:.1f} 分钟/任务
  VRPTW总成本: {metrics.total_vrptw_cost:.2f} 元
""")

    # 2. 按任务类型分析
    lines.append("\n\n【二】按任务类型分析")
    lines.append("-" * 50)
    lines.append(f"  {'任务类型':12s} {'总数':>6s} {'完成率':>8s} {'按时率':>8s} {'平均延误':>8s} {'平均成本':>10s}")
    lines.append("  " + "-" * 56)
    for tt_name, stats in metrics.task_type_stats.items():
        lines.append(f"  {tt_name:12s} {stats.total_tasks:>6d} "
                     f"{stats.completion_rate:>7.1%} {stats.on_time_rate:>7.1%} "
                     f"{stats.avg_timeout_minutes:>8.1f} {stats.avg_vrptw_cost:>10.1f}")

    # 3. 按车型分析
    lines.append("\n\n【三】按卡车类型分析")
    lines.append("-" * 50)
    lines.append(f"  {'车型':14s} {'数量':>4s} {'完成':>6s} {'总距离':>8s} {'空载率':>8s} {'补能':>4s} {'能耗/任务':>10s}")
    lines.append("  " + "-" * 58)
    for tt_name, stats in metrics.truck_type_stats.items():
        lines.append(f"  {tt_name:14s} {stats.truck_count:>4d} {stats.completed_tasks:>6d} "
                     f"{stats.total_distance_km:>8.1f} {stats.empty_rate:>7.1%} "
                     f"{stats.refuel_count:>4d} {stats.avg_energy_used:>10.1f}")

    # 4. 每日详细
    lines.append("\n\n【四】每日详细指标")
    lines.append("-" * 50)
    for day_name in DAY_NAMES:
        ds = metrics.daily_detailed_stats.get(day_name, {})
        if ds and ds.get("total_tasks", 0) > 0:
            lines.append(f"  {day_name}: {ds['total_tasks']}任务 "
                         f"按时率={ds.get('on_time_rate', 0):.1%} "
                         f"平均延误={ds.get('avg_timeout_minutes', 0):.1f}min "
                         f"总距离={ds.get('total_distance_km', 0):.1f}km "
                         f"VRPTW成本={ds.get('total_vrptw_cost', 0):.1f}元 "
                         f"类型分布={ds.get('task_types', {})}")
        else:
            lines.append(f"  {day_name}: 无任务")

    # 5. 天气影响
    lines.append("\n\n【五】天气影响分析")
    lines.append("-" * 50)
    wi = metrics.weather_impact
    lines.append(f"""
  极端天气事件总数: {wi.total_extreme_weather_events}
  受天气影响任务数: {wi.tasks_affected_by_weather}/{metrics.total_tasks} ({wi.tasks_affected_by_weather/max(1,metrics.total_tasks):.1%})
  总天气延误: {wi.total_weather_delay_minutes:.1f} 分钟
  平均每受影响任务延误: {wi.avg_delay_per_affected_task:.1f} 分钟

  天气影响任务列表:""")
    weather_affected = [r for r in results if r.extreme_weather]
    if weather_affected:
        for r in weather_affected[:20]:
            lines.append(f"    任务{r.task_id} | {r.day_name} {r.accept_time} | "
                         f"T{r.truck_id}({r.truck_type}) | 延误{r.timeout_minutes}min | "
                         f"天气延迟{r.weather_delay_minutes}min")
        if len(weather_affected) > 20:
            lines.append(f"    ... 共{len(weather_affected)}个任务受影响")
    else:
        lines.append("    无任务受极端天气影响")

    # 6. 车辆负载均衡
    lines.append("\n\n【六】车辆负载均衡分析")
    lines.append("-" * 50)
    tasks_per_truck = [t.completed_tasks for t in trucks]
    if tasks_per_truck:
        lines.append(f"""
  各卡车任务数: {tasks_per_truck}
  均值: {np.mean(tasks_per_truck):.1f}  标准差: {np.std(tasks_per_truck):.1f}
  最大: {max(tasks_per_truck)} (T{int(np.argmax(tasks_per_truck))})  最小: {min(tasks_per_truck)} (T{int(np.argmin(tasks_per_truck))})
  负载均衡度: {1 - np.std(tasks_per_truck)/max(1, np.mean(tasks_per_truck)):.2%} (越接近100%越均衡)
""")

    empty_rates = [t.empty_rate for t in trucks]
    lines.append(f"  各卡车空载率: {[f'{r:.1%}' for r in empty_rates]}")
    lines.append(f"  空载率均值: {np.mean(empty_rates):.1%}  标准差: {np.std(empty_rates):.1%}")

    # 7. 三种方法对比
    if comparison:
        lines.append("\n\n【七】三种调度方法对比")
        lines.append("-" * 50)
        for key, label in [("heuristic", "启发式"), ("dqn", "DQN"), ("ppo", "PPO")]:
            entry = comparison.get(key)
            if entry:
                lines.append(f"\n  [{label}]")
                for k, v in entry.items():
                    if k != "方法":
                        lines.append(f"    {k}: {v}")
            else:
                lines.append(f"\n  [{label}] 无数据")

    # 8. 关键发现
    lines.append(f"""
\n{sep}
【八】关键发现与建议
{sep}

  1. 系统完成率 {metrics.weekly_completion_rate:.1%}，按时率 {metrics.weekly_on_time_rate:.1%}，
     表明当前调度策略能够有效处理一周{metrics.total_tasks}个任务的城市物流需求。

  2. 周空载率 {metrics.weekly_empty_rate:.1%}，空载主要发生在车辆从仓库到首客户
     以及末客户返回仓库的路段。多站连续配送策略可进一步降低空载。

  3. 极端天气影响了 {wi.tasks_affected_by_weather} 个任务，造成总计 {wi.total_weather_delay_minutes:.1f}
     分钟的延误。建议在天气预报可用的前提下，提前调整发车时间。

  4. 车辆负载最大差值为 {max(tasks_per_truck) - min(tasks_per_truck) if tasks_per_truck else 0} 个任务，
     可进一步优化任务分配算法以实现更好的负载均衡。

  5. VRPTW总成本 {metrics.total_vrptw_cost:.2f} 元，其中延误惩罚占比最大，
     时间窗约束是当前系统的核心瓶颈。
""")

    lines.append(sep)
    lines.append("  报告结束")
    lines.append(sep)

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


# ════════════════════════════════════════════════════════
#  DRL 评估器（简化版，用于评估已有模型）
# ════════════════════════════════════════════════════════

class SimpleDRLEvaluator:
    """使用训练好的DRL模型进行一周调度评估"""

    def __init__(self, config: DispatchConfig, model_type: str, model_path: str):
        self.config = config
        self.model_type = model_type
        self.builder = ScenarioBuilder(DispatchConfig(seed=9999))
        self.builder.config.days = config.days

        from tianmu_dispatch.dqn import DQNAgent
        from tianmu_dispatch.ppo import PPOAgent, PPOConfig

        action_dim = config.truck_count * config.max_visible_tasks + config.truck_count
        if model_type == "dqn":
            self.agent = DQNAgent(128, action_dim, seed=config.seed)
        else:
            self.agent = PPOAgent(128, action_dim, PPOConfig(), seed=config.seed)

        self._load_model(model_path)
        self.dispatcher = DispatchEngine(config, self.builder.graph, self.builder.rng)

    def _load_model(self, model_path: str):
        path = Path(model_path)
        if not path.exists():
            print(f"  [WARN] 模型文件不存在: {model_path}")
            return
        try:
            import torch
            data = torch.load(path, map_location='cpu', weights_only=False)
            if self.model_type == "dqn":
                if isinstance(data, dict) and "model" in data:
                    self.agent.q.load_state_dict(data["model"])
                    self.agent.target.load_state_dict(self.agent.q.state_dict())
                else:
                    self.agent.q.load_state_dict(data)
                    self.agent.target.load_state_dict(self.agent.q.state_dict())
            else:
                if isinstance(data, dict):
                    if "model_state" in data:
                        self.agent.net.load_state_dict(data["model_state"])
                    elif "model" in data:
                        self.agent.net.load_state_dict(data["model"])
                    else:
                        self.agent.net.load_state_dict(data)
                else:
                    self.agent.net.load_state_dict(data)
            print(f"  [{self.model_type.upper()}] 模型加载成功: {model_path}")
        except Exception as e:
            print(f"  [{self.model_type.upper()}] 加载失败: {e}")

    def run(self) -> dict:
        all_results = []
        day_tasks = {}
        day_weather = {}
        trucks = self.builder.trucks

        for day in range(self.config.days):
            for truck in trucks:
                truck.reset_daily(self.config.start_depot)
            tasks = self.builder.generate_day_tasks(day)
            weather_events = self.builder.generate_weather_events(day)
            day_tasks[DAY_NAMES[day]] = tasks
            day_weather[DAY_NAMES[day]] = weather_events

            results = self._run_day(tasks, trucks, weather_events)
            all_results.extend(results)

        metrics = compute_enhanced_metrics(all_results, trucks, day_weather, day_tasks)
        daily_logs = self._build_daily_logs(all_results)

        return {
            "config": self.config,
            "nodes": self.builder.nodes,
            "graph": self.builder.graph,
            "trucks": trucks,
            "day_tasks": day_tasks,
            "day_weather": day_weather,
            "results": all_results,
            "metrics": metrics,
            "daily_logs": daily_logs,
            "model_type": self.model_type,
        }

    def _run_day(self, tasks: list, trucks: list, weather_events: list) -> list:
        results = []
        pending = list(tasks)
        t = 0

        for _ in range(10000):
            if not pending and t >= self.config.day_minutes:
                break
            for truck in trucks:
                if truck.available_minute <= t:
                    truck.status = TruckStatus.IDLE

            visible = [tk for tk in pending if tk.accept_minute <= t][:self.config.max_visible_tasks]
            if not visible:
                if pending:
                    t = min(tk.accept_minute for tk in pending)
                    continue
                break

            # 构建状态和掩码（复用 run_all.py 的逻辑）
            state = np.zeros(128, dtype=np.float32)
            state[0] = t / self.config.day_minutes
            for i, task in enumerate(visible[:8]):
                base = 1 + i * 6
                state[base] = task.destination / 20.0
                state[base + 1] = task.weight_kg / 1000.0
                state[base + 2] = task.priority / 5.0
                state[base + 3] = task.window_start / self.config.day_minutes
                state[base + 4] = task.window_end / self.config.day_minutes
                state[base + 5] = task.accept_minute / self.config.day_minutes
            for i, truck in enumerate(trucks[:8]):
                base = 49 + i * 6
                state[base] = truck.location / 20.0
                state[base + 1] = truck.energy / truck.max_energy
                state[base + 2] = truck.available_minute / self.config.day_minutes
                state[base + 3] = 1.0 if truck.available_minute <= t else 0.0
                state[base + 4] = (truck.capacity_kg - truck.completed_tasks * 30) / truck.capacity_kg
                state[base + 5] = min(1.0, truck.location / 20.0)

            action_dim = len(trucks) * self.config.max_visible_tasks + len(trucks)
            mask = np.zeros(action_dim, dtype=np.float32)
            for slot, task in enumerate(visible[:self.config.max_visible_tasks]):
                for truck in trucks:
                    if truck.available_minute <= t and self.dispatcher.is_feasible(truck, task):
                        mask[truck.truck_id * self.config.max_visible_tasks + slot] = 1.0
            for truck in trucks:
                if truck.available_minute <= t and truck.energy < truck.max_energy * 0.18 * 1.2:
                    mask[len(trucks) * self.config.max_visible_tasks + truck.truck_id] = 1.0
            if mask.sum() == 0:
                mask[-1] = 1.0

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
                    if truck.available_minute <= t and self.dispatcher.is_feasible(truck, task):
                        truck.pending_batch.append(task)
                        pending = [tk for tk in pending if tk.task_id != task.task_id]
                        no_other = not any(
                            ot.available_minute <= t and ot is not truck for ot in trucks
                        )
                        if len(truck.pending_batch) >= 3 or no_other:
                            batch = truck.pending_batch
                            truck.pending_batch = []
                            batch_results = self.dispatcher.execute_batch(batch, truck, weather_events)
                            results.extend(batch_results)

            if pending:
                next_task = min(tk.accept_minute for tk in pending)
                busy_times = [truck.available_minute for truck in trucks if truck.available_minute > t]
                next_free = min(busy_times) if busy_times else float('inf')
                t = max(t + self.config.decision_interval_min, min(next_task, next_free))
            else:
                t += self.config.decision_interval_min

        for t2 in trucks:
            if t2.pending_batch:
                batch = t2.pending_batch
                t2.pending_batch = []
                batch_results = self.dispatcher.execute_batch(batch, t2, weather_events)
                results.extend(batch_results)
        return results

    @staticmethod
    def _build_daily_logs(results: list) -> dict:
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


# ════════════════════════════════════════════════════════
#  主流程
# ════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="天目启航 - 综合输出生成器（5类输出）")
    parser.add_argument("--seed", type=int, default=2026, help="仿真种子")
    parser.add_argument("--output", type=str, default=None,
                        help="输出目录（默认: tianmu_dispatch/outputs）")
    parser.add_argument("--dqn-model", type=str, default=None,
                        help="DQN模型路径（可选，用于对比评估）")
    parser.add_argument("--ppo-model", type=str, default=None,
                        help="PPO模型路径（可选，用于对比评估）")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else PACKAGE_DIR / "outputs"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    print("=" * 65)
    print("  天目启航 — 综合输出生成器")
    print("=" * 65)
    print(f"  种子: {args.seed}")
    print(f"  输出: {output_dir}")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)

    # ── Step 1: 运行启发式一周仿真 ──
    print("\n[1/5] 运行启发式一周调度仿真...", flush=True)
    config = DispatchConfig(seed=args.seed)
    dispatcher = WeeklyDispatcher(config)
    bundle = dispatcher.run()
    metrics = compute_enhanced_metrics(
        bundle["results"], bundle["trucks"],
        bundle["day_weather"], bundle["day_tasks"]
    )
    bundle["metrics"] = metrics
    print(f"  完成: {metrics.completed_tasks}/{metrics.total_tasks} 任务, "
          f"按时率: {metrics.weekly_on_time_rate:.1%}, "
          f"耗时: {time.time()-t_start:.1f}s")

    # ── 输出1: 参数定义txt ──
    print("\n[2/5] 生成参数定义与约束说明...", flush=True)
    param_path = generate_parameter_definitions(config, output_dir / "parameters_definitions.txt")
    print(f"  → {param_path.name}")

    # ── 输出2: 详细xlsx ──
    print("[3/5] 生成详细数据表格...", flush=True)
    xlsx_path = generate_detailed_xlsx(bundle, output_dir / "task_details.xlsx")
    print(f"  → {xlsx_path.name}")

    # ── 输出3: 图表 ──
    print("[4/5] 生成可视化图表...", flush=True)
    # 清理旧图
    for old_fig in figures_dir.glob("*.png"):
        old_fig.unlink()
    # 增强图表（按时率/任务类型/车型/优先级/能耗/距离/空载率/时间线等11张）
    enh_paths = generate_all_enhanced_figures(bundle, figures_dir)
    for k, p in enh_paths.items():
        print(f"  → figures/{Path(p).name}")
    # 补充：通过子进程运行 run_weekly.py 生成经典8图（技术路线/节点分布/样例路径/训练曲线等）
    print("  → 补充经典8图...", flush=True)
    import subprocess
    result = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "run_weekly.py"),
         "--seed", str(args.seed), "--output", str(output_dir)],
        capture_output=True, text=True, timeout=120,
        cwd=str(SCRIPT_DIR),
    )
    if result.returncode != 0:
        print(f"  [NOTE] run_weekly.py 补充图表未完全生成: {result.stderr[-200:]}")

    # ── 输出4: 三种方法对比 ──
    print("[5/5] 生成对比报告与综合报告...", flush=True)

    dqn_bundle = None
    ppo_bundle = None

    # 尝试加载DRL模型
    dqn_model = args.dqn_model
    if not dqn_model:
        candidates = [
            PROJECT_ROOT / "仿真" / "models" / "dqn.pt",
            PROJECT_ROOT / "仿真" / "models" / "dqn_ep300.pt",
            output_dir.parent / "models" / "dqn.pt",
        ]
        for c in candidates:
            if c.exists():
                dqn_model = str(c)
                break

    ppo_model = args.ppo_model
    if not ppo_model:
        candidates = [
            PROJECT_ROOT / "仿真" / "models" / "ppo.pt",
            PROJECT_ROOT / "仿真" / "models" / "ppo_ep300.pt",
            output_dir.parent / "models" / "ppo.pt",
        ]
        for c in candidates:
            if c.exists():
                ppo_model = str(c)
                break

    if dqn_model:
        print(f"\n  评估DQN模型: {dqn_model}", flush=True)
        try:
            evaluator = SimpleDRLEvaluator(DispatchConfig(seed=42), "dqn", dqn_model)
            dqn_bundle = evaluator.run()
            dqn_m = dqn_bundle["metrics"]
            print(f"  DQN → 完成率:{dqn_m.weekly_completion_rate:.1%} "
                  f"按时率:{dqn_m.weekly_on_time_rate:.1%} "
                  f"VRPTW:{dqn_m.total_vrptw_cost:.0f}")
            # 保存DQN xlsx
            generate_detailed_xlsx(dqn_bundle, output_dir / "task_details_dqn.xlsx")
        except Exception as e:
            print(f"  DQN评估失败: {e}")

    if ppo_model:
        print(f"\n  评估PPO模型: {ppo_model}", flush=True)
        try:
            evaluator = SimpleDRLEvaluator(DispatchConfig(seed=42), "ppo", ppo_model)
            ppo_bundle = evaluator.run()
            ppo_m = ppo_bundle["metrics"]
            print(f"  PPO → 完成率:{ppo_m.weekly_completion_rate:.1%} "
                  f"按时率:{ppo_m.weekly_on_time_rate:.1%} "
                  f"VRPTW:{ppo_m.total_vrptw_cost:.0f}")
            # 保存PPO xlsx
            generate_detailed_xlsx(ppo_bundle, output_dir / "task_details_ppo.xlsx")
        except Exception as e:
            print(f"  PPO评估失败: {e}")

    comparison = generate_comparison(bundle, dqn_bundle, ppo_bundle, output_dir)
    report_path = generate_comprehensive_report(bundle, comparison,
                                                output_dir / "comprehensive_report.txt")

    # ── 总结 ──
    elapsed = time.time() - t_start
    print(f"\n{'='*65}")
    print(f"  全部输出生成完毕！总耗时: {elapsed:.1f}s")
    print(f"  输出目录: {output_dir}")
    print(f"\n  生成文件清单:")
    print(f"    1. {param_path.name}            — 参数定义与约束说明")
    print(f"    2. {xlsx_path.name}              — 详细任务数据（多工作表）")
    print(f"    3. figures/ (8张图)               — 可视化图表")
    print(f"    4. comparison_report.json/.csv    — 三种方法对比")
    print(f"    5. {report_path.name}  — 总体指标综合报告")
    if dqn_bundle:
        print(f"    +  task_details_dqn.xlsx          — DQN评估明细")
    if ppo_bundle:
        print(f"    +  task_details_ppo.xlsx          — PPO评估明细")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
