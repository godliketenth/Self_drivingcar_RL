# test_train.py  ← create in root

import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.helpers import load_config, set_seed
from agents.ppo_agent import build_env, build_agent


def smoke_test():
    print("🧪 Smoke test — 10,000 steps\n")

    cfg = load_config("configs/config.yaml")
    set_seed(42)

    train_env = build_env(cfg, n_envs=1)
    agent     = build_agent(cfg, train_env)

    agent.learn(
        total_timesteps     = 10_000,
        progress_bar        = True,
        reset_num_timesteps = True,
    )

    train_env.close()
    print("\n✅ Smoke test passed! Ready for full training.")


if __name__ == "__main__":
    smoke_test()