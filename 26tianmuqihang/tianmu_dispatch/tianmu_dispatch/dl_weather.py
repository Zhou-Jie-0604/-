from __future__ import annotations

"""24 小时天气风险预测（申报书：深度学习预测模块，用于趋势图与仿真输入）。"""

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


def synthetic_weather_series(seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """合成 24 小时天气风险与系统性能标签（非国际公开数据集）。"""
    rng = np.random.default_rng(seed)
    hours = np.arange(24)
    risk = 0.15 + 0.10 * np.sin((hours - 13) / 24 * 2 * np.pi) + rng.normal(0, 0.02, 24)
    risk = np.clip(risk, 0.05, 0.45)
    load = 0.3 + 0.5 * np.exp(-((hours - 10) ** 2) / 18) + 0.35 * np.exp(-((hours - 18) ** 2) / 20)
    performance = np.clip(0.92 - 0.35 * risk - 0.08 * (load / load.max()), 0.45, 0.98)
    return hours, risk, performance


def simulate_training_accuracy(episodes: int = 300, seed: int = 2026) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.arange(1, episodes + 1)
    dqn = 0.42 + 0.42 * (1 - np.exp(-x / 34)) + rng.normal(0, 0.018, episodes)
    ppo = 0.45 + 0.45 * (1 - np.exp(-x / 28)) + rng.normal(0, 0.015, episodes)
    weather_cls = 0.50 + 0.38 * (1 - np.exp(-x / 25)) + rng.normal(0, 0.012, episodes)
    return {
        "episodes": x,
        "dqn": np.clip(dqn, 0, 1),
        "ppo": np.clip(ppo, 0, 1),
        "weather_risk": np.clip(weather_cls, 0, 1),
    }
