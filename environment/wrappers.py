# environment/wrappers.py

import gymnasium as gym
import numpy as np


class NormalizeObservation(gym.ObservationWrapper):
    """
    Normalize observations to roughly [-1, 1] range.

    Why?
    Neural networks train much faster and more stably when
    inputs are small numbers close to zero.
    Raw MetaDrive observations can have very different scales.
    """

    def __init__(self, env):
        super().__init__(env)

    def observation(self, obs):
        # Clip extreme values then normalize to [-1, 1]
        obs = np.clip(obs, -10.0, 10.0)
        obs = obs / 10.0
        return obs.astype(np.float32)


def make_env(config_path: str = "configs/config.yaml"):
    """
    Factory function — creates a fully wrapped, ready-to-train environment.
    SB3 will call this function to create the environment.

    Using a factory function is standard practice — it lets SB3
    create multiple parallel environments easily later.
    """
    from environment.driving_env import SelfDrivingEnv

    env = SelfDrivingEnv(config_path)
    env = NormalizeObservation(env)   # normalize observations
    return env