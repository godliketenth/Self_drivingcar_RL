# watch_agent_3d.py  ← Windows only

import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from stable_baselines3 import PPO
from metadrive.envs import MetaDriveEnv
from utils.helpers import load_config


def watch_3d(n_episodes: int = 3, record: bool = True):
    """
    Run agent with full 3D rendering.
    Works on Windows — Panda3D opens natively.
    Set record=True to also save mp4 videos.
    """
    cfg     = load_config("configs/config.yaml")
    env_cfg = cfg["environment"]
    r_cfg   = cfg["reward"]

    os.makedirs("recordings", exist_ok=True)

    metadrive_config = {
        "num_scenarios"        : env_cfg["num_scenarios"],
        "start_seed"           : env_cfg["start_seed"],
        "traffic_density"      : env_cfg["traffic_density"],
        "horizon"              : env_cfg["max_episode_steps"],

        # 3D rendering ON — works on Windows
        "use_render"           : True,
        "window_size"          : (1280, 720),

        "driving_reward"       : r_cfg["driving_reward"],
        "speed_reward"         : r_cfg["speed_reward"],
        "success_reward"       : r_cfg["success_reward"],
        "out_of_road_penalty"  : r_cfg["out_of_road_penalty"],
        "crash_vehicle_penalty": abs(r_cfg["crash_penalty"]),
    }

    print("🎮 Launching 3D viewer...")
    print("   Press Win+G to open Xbox Game Bar and record screen\n")

    env   = MetaDriveEnv(metadrive_config)
    model = PPO.load("checkpoints/best_model", env=None)

    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward = 0
        done      = False
        frames    = []

        print(f"🚗 Episode {ep + 1} starting...")

        while not done:
            action, _                                = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward                               += reward
            done                                     = terminated or truncated

            # Capture frame for mp4 if recording
            if record:
                frame = env.render(mode="rgb_array")
                if frame is not None:
                    frames.append(cv2.cvtColor(
                        np.array(frame), cv2.COLOR_RGB2BGR
                    ))

        # Save mp4
        if record and frames:
            out_path = f"recordings/episode_{ep+1}_3d.mp4"
            h, w     = frames[0].shape[:2]
            writer   = cv2.VideoWriter(
                out_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                30, (w, h)
            )
            for f in frames:
                writer.write(f)
            writer.release()
            print(f"   💾 Saved → {out_path}")

        print(f"   Reward : {ep_reward:.2f}")
        print(f"   Crashed: {info.get('crash', False)}")
        print(f"   Success: {info.get('arrive_dest', False)}\n")

    env.close()
    print("✅ Done!")


if __name__ == "__main__":
    watch_3d()