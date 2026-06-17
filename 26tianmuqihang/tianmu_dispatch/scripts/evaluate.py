from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tianmu_dispatch import CityLogisticsEnv, SimulationConfig
from tianmu_dispatch.baselines import PriorityRulePolicy, run_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    env = CityLogisticsEnv(SimulationConfig(seed=args.seed))
    _, metrics = run_episode(env, PriorityRulePolicy(), seed=args.seed)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
