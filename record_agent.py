# record_agent.py

import os, sys, logging
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
logging.getLogger("metadrive").setLevel(logging.ERROR)

import numpy as np
import cv2
import pygame
from stable_baselines3 import PPO
from metadrive.envs import MetaDriveEnv
from metadrive.obs.top_down_obs_impl import (
    WorldSurface, LaneGraphics, ObjectGraphics, history_object
)
from utils.helpers import load_config


RESOLUTION = (800, 800)


def render_top_down(env) -> np.ndarray:
    surface = WorldSurface(RESOLUTION, 0, pygame.Surface(RESOLUTION))
    surface.move_display_window_to(env.agent.position)

    # Draw all lanes
    for _from, to_dict in env.current_map.road_network.graph.items():
        for _to, lanes in to_dict.items():
            for lane in lanes:
                LaneGraphics.display(
                    lane, surface,
                    two_side=True,
                    use_line_color=False,
                    color=(128, 128, 128)
                )

    # Build history_object with correct positional field order:
    # ('name', 'position', 'heading_theta', 'WIDTH', 'LENGTH', 'color', 'done', 'type')
    agent   = env.agent
    color   = ObjectGraphics.EGO_COLOR
    ego_obj = history_object(
        "ego",                  # name
        agent.position,         # position
        agent.heading_theta,    # heading_theta
        agent.WIDTH,            # WIDTH
        agent.LENGTH,           # LENGTH
        color,                  # color
        False,                  # done
        None                    # type
    )

    ObjectGraphics.display(ego_obj, surface, color, agent.heading_theta)

    frame = pygame.surfarray.array3d(surface)
    frame = np.transpose(frame, (1, 0, 2))
    return frame

def record(n_episodes: int = 3, output_dir: str = "recordings"):
    os.makedirs(output_dir, exist_ok=True)
    print("🎥 Recording agent episodes...\n")

    # Headless pygame — no display window needed
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    pygame.display.set_mode(RESOLUTION)

    cfg     = load_config("configs/config.yaml")
    env_cfg = cfg["environment"]
    r_cfg   = cfg["reward"]

    metadrive_config = {
        "num_scenarios"        : env_cfg["num_scenarios"],
        "start_seed"           : env_cfg["start_seed"],
        "traffic_density"      : env_cfg["traffic_density"],
        "horizon"              : env_cfg["max_episode_steps"],
        "use_render"           : False,
        "driving_reward"       : r_cfg["driving_reward"],
        "speed_reward"         : r_cfg["speed_reward"],
        "success_reward"       : r_cfg["success_reward"],
        "out_of_road_penalty"  : r_cfg["out_of_road_penalty"],
        "crash_vehicle_penalty": abs(r_cfg["crash_penalty"]),
    }

    env   = MetaDriveEnv(metadrive_config)
    model = PPO.load("checkpoints/ppo_driving_final", env=None)

    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward = 0
        done      = False
        frames    = []

        print(f"🚗 Recording episode {ep + 1}...")

        while not done:
            action, _                                = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward                               += reward
            done                                     = terminated or truncated

            try:
                frame = render_top_down(env)
                frames.append(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            except Exception as e:
                print(f"   Frame error: {type(e).__name__}: {e}")
                pass

        if frames:
            out_path = os.path.join(output_dir, f"episode_{ep+1}.mp4")
            h, w     = frames[0].shape[:2]
            writer   = cv2.VideoWriter(
                out_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                30, (w, h)
            )
            for f in frames:
                writer.write(f)
            writer.release()
            print(f"   💾 Saved → {out_path}  ({len(frames)} frames)")
        else:
            print("   ⚠️  No frames captured")

        print(f"   Reward : {ep_reward:.2f}")
        print(f"   Crashed: {info.get('crash', False)}")
        print(f"   Success: {info.get('arrive_dest', False)}\n")

    env.close()
    pygame.quit()
    print(f"✅ Done! Check: {output_dir}/")


if __name__ == "__main__":
    record()