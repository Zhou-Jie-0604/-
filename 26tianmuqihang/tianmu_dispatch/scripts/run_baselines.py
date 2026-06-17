from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tianmu_dispatch import CityLogisticsEnv, SimulationConfig
from tianmu_dispatch.baselines import (
    EarliestDeadlinePolicy,
    NearestFeasiblePolicy,
    PriorityRulePolicy,
    RandomFeasiblePolicy,
    evaluate_policy,
)


POLICIES = {
    "random": lambda: RandomFeasiblePolicy(seed=0),
    "deadline": EarliestDeadlinePolicy,
    "nearest": NearestFeasiblePolicy,
    "priority": PriorityRulePolicy,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    def env_factory():
        return CityLogisticsEnv(SimulationConfig(seed=args.seed))

    results = {}
    for name, factory in POLICIES.items():
        results[name] = evaluate_policy(env_factory, factory, episodes=args.episodes, seed=args.seed)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
