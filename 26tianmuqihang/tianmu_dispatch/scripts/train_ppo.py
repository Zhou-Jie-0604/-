from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tianmu_dispatch import CityLogisticsEnv, SimulationConfig
from tianmu_dispatch.ppo import PPOAgent, PPOConfig, compute_gae


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="models/ppo.pt")
    args = parser.parse_args()

    env = CityLogisticsEnv(SimulationConfig(seed=args.seed))
    cfg = PPOConfig()
    agent = PPOAgent(env.observation_dim, env.action_dim, cfg, seed=args.seed)
    for episode in range(args.episodes):
        obs, actions, rewards, values, logp, dones, masks = [], [], [], [], [], [], []
        state = env.reset(seed=args.seed + episode)
        done = False
        total_reward = 0.0
        while not done:
            mask = env.action_mask()
            action, action_logp, value = agent.act(state, mask)
            next_state, reward, done, info = env.step(action)
            obs.append(state)
            actions.append(action)
            rewards.append(reward)
            values.append(value)
            logp.append(action_logp)
            dones.append(done)
            masks.append(mask)
            state = next_state
            total_reward += reward
        adv, returns = compute_gae(np.asarray(rewards), np.asarray(values), np.asarray(dones), cfg.gamma, cfg.gae_lambda)
        agent.update({
            "obs": np.asarray(obs),
            "actions": np.asarray(actions),
            "logp": np.asarray(logp),
            "returns": returns,
            "advantages": adv,
            "masks": np.asarray(masks),
        })
        if (episode + 1) % 10 == 0:
            print(f"episode={episode + 1} reward={total_reward:.2f} completion={info['completion_rate']:.3f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import torch
    torch.save(agent.net.state_dict(), str(out))


if __name__ == "__main__":
    main()
