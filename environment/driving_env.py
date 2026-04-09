# environment/driving_env.py

import gymnasium as gym
import numpy as np
from metadrive.envs import MetaDriveEnv
from utils.helpers import load_config


class SelfDrivingEnv(gym.Env):
    """
    Custom Gymnasium wrapper around MetaDrive.
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        super(SelfDrivingEnv, self).__init__()

        self.cfg = load_config(config_path)
        env_cfg  = self.cfg["environment"]
        r_cfg    = self.cfg["reward"]

        # ✅ Only valid MetaDrive keys — removed use_lateral_obs
        metadrive_config = {
            "num_scenarios"       : env_cfg["num_scenarios"],
            "start_seed"          : env_cfg["start_seed"],
            "traffic_density"     : env_cfg["traffic_density"],
            "horizon"             : env_cfg["max_episode_steps"],
            "use_render"          : env_cfg["use_render"],

            # Pass reward weights directly — MetaDrive supports these natively
            "driving_reward"      : r_cfg["driving_reward"],
            "speed_reward"        : r_cfg["speed_reward"],
            "success_reward"      : r_cfg["success_reward"],
            "out_of_road_penalty" : r_cfg["out_of_road_penalty"],
            "crash_vehicle_penalty": abs(r_cfg["crash_penalty"]),  # MetaDrive expects positive
        }

        self._env = MetaDriveEnv(metadrive_config)

        self.observation_space = self._env.observation_space
        self.action_space      = self._env.action_space

        self.episode_reward = 0.0
        self.episode_steps  = 0

    def reset(self, seed=None, options=None):
        # MetaDrive doesn't accept 'options' keyword — only pass seed
        obs, info = self._env.reset(seed=seed)
        self.episode_reward = 0.0
        self.episode_steps  = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self._env.step(action)

        # Still apply our custom shaping on top
        reward = self._compute_reward(reward, info)

        self.episode_reward += reward
        self.episode_steps  += 1

        return obs, reward, terminated, truncated, info

    def render(self):
        return self._env.render()

    def close(self):
        self._env.close()

    def _compute_reward(self, base_reward: float, info: dict) -> float:
        """
        MetaDrive already computes a base reward using our weights above.
        We add small extra shaping on top for better learning signal.
        """
        reward = base_reward

        # Extra penalty if agent is completely stopped (speed near 0)
        speed = info.get("speed", 0.0)
        if speed < 1.0:
            reward -= 0.05   # discourage standing still

        return reward