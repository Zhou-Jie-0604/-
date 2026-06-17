# 天目启航 —— 城市物流智能调度系统

基于深度强化学习（Deep Reinforcement Learning）的高动态城市物流车辆调度优化系统。针对电动卡车在复杂城市环境下的任务分配与路径规划问题，对比 **DQN**（Deep Q-Network）与 **PPO**（Proximal Policy Optimization）两种算法，并与启发式基线方法进行量化评估。

## 项目背景

城市物流面临任务类型多样（普通配送、冷链、危险品、紧急任务）、车辆异构（通用卡车、冷链车、危化品车、大型卡车）、天气变化、时间窗约束等多重挑战。本项目构建了**带时间窗的车辆路径问题（VRPTW）** 的强化学习模型，以 1 分钟为决策粒度进行离散事件仿真。

## 核心功能

- **多类型任务建模**：普通配送 / 冷链 / 危险品 / 紧急任务，不同优先级和约束
- **异构车队管理**：电动卡车，支持不同载重、能耗、专用功能
- **天气事件模拟**：动态天气对道路条件和能耗的影响
- **时间窗约束**：早到等待惩罚 + 晚到延误惩罚
- **充电/补能策略**：电动卡车电量管理与充电站调度
- **周级仿真**：7 天完整仿真，输出每日指标和汇总报告

## 算法对比

| 方法 | 说明 |
|------|------|
| **DQN** | Deep Q-Network，离散动作空间的深度强化学习 |
| **PPO** | Proximal Policy Optimization，策略梯度方法 |
| **Heuristic** | 启发式贪心基线（最短距离优先 / 最早截止时间优先） |

## 项目结构

```
26tianmuqihang/
└── tianmu_dispatch/
    ├── tianmu_dispatch/         # 核心库
    │   ├── config.py            # 仿真配置与超参数
    │   ├── entities.py          # 数据实体（Node, Task, Truck, WeatherEvent）
    │   ├── env.py               # Gym 风格强化学习环境
    │   ├── dispatch.py          # 调度引擎（任务分配逻辑）
    │   ├── graph.py             # 路网图与距离矩阵
    │   ├── dqn.py               # DQN 算法实现
    │   ├── ppo.py               # PPO 算法实现
    │   ├── baselines.py         # 启发式基线方法
    │   ├── cost_model.py        # 成本模型
    │   ├── dl_weather.py        # 深度学习天气预测
    │   ├── replay.py            # 经验回放缓冲区
    │   ├── visualization.py     # 可视化模块
    │   ├── enhanced_viz.py      # 增强可视化
    │   ├── metrics.py           # 评估指标
    │   └── weekly_simulation.py # 周级仿真器
    ├── scripts/                 # 运行脚本
    │   ├── train_dqn.py         # DQN 训练脚本
    │   ├── train_ppo.py         # PPO 训练脚本
    │   ├── run_baselines.py     # 基线方法运行
    │   ├── run_weekly.py        # 周级仿真运行
    │   ├── evaluate.py          # 模型评估
    │   ├── full_pipeline.py     # 完整流水线
    │   └── generate_all_outputs.py  # 批量生成报告
    └── outputs/                 # 输出结果
        ├── models/              # 训练好的模型权重 (.pt)
        ├── drl_dqn/             # DQN 结果
        ├── drl_ppo/             # PPO 结果
        ├── heuristic/           # 启发式方法结果
        └── figures/             # 对比图表
```

## 评估指标

- **准时率**（On-Time Rate）：在时间窗内完成的任务比例
- **空驶率**（Empty Rate）：空载行驶距离占比
- **能耗**（Energy Consumption）：总能耗与单位任务能耗
- **完成率**（Completion Rate）：任务完成比例
- **成本**：固定成本 + 行驶成本 + 等待/延误惩罚

## 快速开始

### 环境要求

- Python 3.10+
- PyTorch 2.x
- NumPy, Matplotlib, Pandas

### 安装依赖

```bash
cd 26tianmuqihang
python -m venv venv
source venv/bin/activate   # Linux/Mac
# 或 venv\Scripts\activate  # Windows
pip install torch numpy matplotlib pandas
```

### 运行训练

```bash
# 训练 DQN
python tianmu_dispatch/scripts/train_dqn.py

# 训练 PPO
python tianmu_dispatch/scripts/train_ppo.py
```

### 运行完整流水线

```bash
python tianmu_dispatch/scripts/full_pipeline.py
```

### 查看结果

输出结果位于 `tianmu_dispatch/outputs/` 目录下，包括：
- `comparison_report.csv/json` — 三种方法的对比报告
- `comprehensive_report.txt` — 综合评估报告
- 各子目录下的 `figures/` — 可视化图表

---

## License

本项目仅用于学术研究与教育目的。

---

*天目启航 — 让城市物流更智能*
