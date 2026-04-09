# training/train.py

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.helpers import load_config, set_seed
from utils.logger import build_callbacks
from agents.ppo_agent import build_env, build_agent


def train():
    print("=" * 50)
    print("   🚗 Self Driving RL — Training Started")
    print("=" * 50)

    cfg    = load_config("configs/config.yaml")
    n_envs = cfg["training"]["n_envs"]

    set_seed(cfg["environment"]["start_seed"])

    # Training env — uses all parallel envs
    print(f"\n🔧 Building {n_envs} parallel training environments...")
    train_env = build_env(cfg, n_envs=n_envs)

    # Eval env — always single env, clean & separate
    print("🔧 Building evaluation environment...")
    eval_env = build_env(cfg, n_envs=1)

    print("🤖 Building PPO agent...")
    agent = build_agent(cfg, train_env)

    callbacks = build_callbacks(cfg, eval_env)

    print("🏁 Starting training...\n")
    print("  💡 Monitor live:")
    print("     tensorboard --logdir logs/\n")

    agent.learn(
        total_timesteps     = cfg["training"]["total_timesteps"],
        callback            = callbacks,
        progress_bar        = True,
        reset_num_timesteps = True,
        tb_log_name         = "PPO_driving"
    )

    final_path = os.path.join(cfg["training"]["checkpoint_dir"], "ppo_driving_final")
    agent.save(final_path)

    print(f"\n✅ Training complete!")
    print(f"💾 Final model saved → {final_path}.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    train()