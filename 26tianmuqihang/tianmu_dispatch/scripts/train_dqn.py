from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tianmu_dispatch import CityLogisticsEnv, SimulationConfig
from tianmu_dispatch.dqn import DQNAgent
from tianmu_dispatch.replay import Transition


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="models/dqn.pt")
    args = parser.parse_args()

    env = CityLogisticsEnv(SimulationConfig(seed=args.seed))
    agent = DQNAgent(env.observation_dim, env.action_dim, seed=args.seed)
    for episode in range(args.episodes):
        state = env.reset(seed=args.seed + episode)
        done = False
        total_reward = 0.0
        while not done:
            mask = env.action_mask()
            action = agent.act(state, mask)
            next_state, reward, done, info = env.step(action)
            next_mask = env.action_mask()
            agent.observe(Transition(state, action, reward, next_state, done, mask, next_mask))
            state = next_state
            total_reward += reward
        if (episode + 1) % 10 == 0:
            print(f"episode={episode + 1} reward={total_reward:.2f} completion={info['completion_rate']:.3f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(out))


if __name__ == "__main__":
    main()
