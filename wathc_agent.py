# watch_agent.py

import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from stable_baselines3 import PPO
from metadrive.envs import MetaDriveEnv
from utils.helpers import load_config


def watch(n_episodes: int = 3):
    print("🎮 Launching visual playback...\n")

    cfg     = load_config("configs/config.yaml")
    env_cfg = cfg["environment"]
    r_cfg   = cfg["reward"]

    # Build MetaDrive config directly with render FORCED ON
    metadrive_config = {
        "num_scenarios"        : env_cfg["num_scenarios"],
        "start_seed"           : env_cfg["start_seed"],
        "traffic_density"      : env_cfg["traffic_density"],
        "horizon"              : env_cfg["max_episode_steps"],
        "use_render"           : True,          # ← forced ON here directly

        "driving_reward"       : r_cfg["driving_reward"],
        "speed_reward"         : r_cfg["speed_reward"],
        "success_reward"       : r_cfg["success_reward"],
        "out_of_road_penalty"  : r_cfg["out_of_road_penalty"],
        "crash_vehicle_penalty": abs(r_cfg["crash_penalty"]),
    }

    # Create raw MetaDrive env (no wrappers needed for watching)
    env   = MetaDriveEnv(metadrive_config)
    model = PPO.load("checkpoints/ppo_driving_final", env=None)

    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward = 0
        done      = False

        print(f"🚗 Episode {ep + 1} starting...")

        while not done:
            action, _          = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward         += reward
            done               = terminated or truncated

        print(f"   Reward : {ep_reward:.2f}")
        print(f"   Crashed: {info.get('crash', False)}")
        print(f"   Success: {info.get('arrive_dest', False)}\n")

    env.close()
    print("✅ Playback complete!")


if __name__ == "__main__":
    watch()