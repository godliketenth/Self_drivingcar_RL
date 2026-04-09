# evaluation/evaluate.py

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import PPO
from agents.ppo_agent import build_env
from utils.helpers import load_config


def evaluate(checkpoint_path: str = None):
    print("=" * 55)
    print("   🚗 Self Driving RL — Evaluation")
    print("=" * 55)

    cfg = load_config("configs/config.yaml")

    # Use final model if no path specified
    if checkpoint_path is None:
        checkpoint_path = os.path.join(
            cfg["training"]["checkpoint_dir"],
            "ppo_driving_final"
        )

    # Build a fresh eval environment (no parallelism needed)
    print("\n🔧 Building evaluation environment...")
    eval_env = build_env(cfg, n_envs=1)

    # Load trained model
    print(f"📂 Loading model: {checkpoint_path}.zip\n")
    model = PPO.load(checkpoint_path, env=eval_env)

    # -------------------------------------------------------
    # Run evaluation episodes
    # -------------------------------------------------------
    n_episodes = cfg["evaluation"]["n_eval_episodes"]

    # Metric trackers
    rewards      = []
    lengths      = []
    successes    = []
    crashes      = []
    out_of_roads = []
    speeds       = []

    print(f"▶️  Running {n_episodes} evaluation episodes...\n")
    print(f"  {'Episode':>7} | {'Reward':>8} | {'Steps':>6} | "
          f"{'Speed':>6} | {'Crash':>6} | {'Success':>7}")
    print("  " + "-" * 55)

    for ep in range(n_episodes):
        obs          = eval_env.reset()
        ep_reward    = 0.0
        ep_steps     = 0
        ep_speed_sum = 0.0
        done         = False

        while not done:
            # deterministic=True → always pick best action (no exploration)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)

            ep_reward    += reward[0]
            ep_steps     += 1
            ep_speed_sum += info[0].get("speed", 0.0)

        # Collect episode metrics
        avg_speed   = ep_speed_sum / max(ep_steps, 1)
        crashed     = info[0].get("crash", False)
        success     = info[0].get("arrive_dest", False)
        out_of_road = info[0].get("out_of_road", False)

        rewards.append(ep_reward)
        lengths.append(ep_steps)
        crashes.append(crashed)
        successes.append(success)
        out_of_roads.append(out_of_road)
        speeds.append(avg_speed)

        print(f"  {ep+1:>7} | {ep_reward:>8.2f} | {ep_steps:>6} | "
              f"{avg_speed:>5.1f}  | {str(crashed):>6} | {str(success):>7}")

    # -------------------------------------------------------
    # Final Summary
    # -------------------------------------------------------
    print("\n" + "=" * 55)
    print("   📊 Evaluation Summary")
    print("=" * 55)
    print(f"  Episodes evaluated  : {n_episodes}")
    print(f"  Avg Reward          : {np.mean(rewards):>8.2f} ± {np.std(rewards):.2f}")
    print(f"  Avg Episode Length  : {np.mean(lengths):>8.1f} steps")
    print(f"  Avg Speed           : {np.mean(speeds):>8.2f} km/h")
    print(f"  Success Rate        : {np.mean(successes)*100:>8.1f}%")
    print(f"  Crash Rate          : {np.mean(crashes)*100:>8.1f}%")
    print(f"  Out of Road Rate    : {np.mean(out_of_roads)*100:>8.1f}%")
    print(f"  Best Episode Reward : {max(rewards):>8.2f}")
    print(f"  Worst Episode Reward: {min(rewards):>8.2f}")
    print("=" * 55)

    eval_env.close()
    return {
        "mean_reward"   : np.mean(rewards),
        "success_rate"  : np.mean(successes),
        "crash_rate"    : np.mean(crashes),
        "mean_speed"    : np.mean(speeds),
    }


if __name__ == "__main__":
    evaluate()