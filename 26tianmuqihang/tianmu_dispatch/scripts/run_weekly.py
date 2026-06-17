from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tianmu_dispatch.config import SimulationConfig
from tianmu_dispatch.visualization import generate_all_figures
from tianmu_dispatch.weekly_simulation import WeeklySimulator, save_weekly_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="运行一周 VRPTW 物流调度仿真")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=str, default="outputs")
    args = parser.parse_args()

    config = SimulationConfig(seed=args.seed)
    simulator = WeeklySimulator(config)
    bundle = simulator.run()
    paths = save_weekly_outputs(bundle, args.output)
    fig_paths = generate_all_figures(bundle, Path(args.output) / "figures")

    print("=" * 50)
    print("一周仿真完成")
    print(json.dumps(bundle["metrics"].to_dict(), ensure_ascii=False, indent=2))
    print("\n输出文件:")
    for k, p in {**paths, **{f"fig_{k}": v for k, v in fig_paths.items()}}.items():
        print(f"  {k}: {p}")


if __name__ == "__main__":
    main()
