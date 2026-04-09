# agents/ppo_agent.py

import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from utils.helpers import load_config, get_device
from environment.wrappers import make_env


def build_env(cfg: dict, n_envs: int = 1):
    """
    Build vectorized environment.

    SubprocVecEnv — runs each env in its OWN process (true parallelism)
                    this is what actually keeps the GPU busy
    DummyVecEnv   — runs envs sequentially in one process (used for n_envs=1)
    VecMonitor    — records episode stats for TensorBoard
    """
    if n_envs == 1:
        # Single env — DummyVecEnv is fine
        env = DummyVecEnv([make_env])
    else:
        # Multiple envs — SubprocVecEnv for TRUE parallelism
        # Each env gets a different seed so they explore different scenarios
        env = SubprocVecEnv([
            make_env for _ in range(n_envs)
        ], start_method="fork")       # "fork" is correct for Mac/Linux
                                      # Windows version uses "spawn"

    env = VecMonitor(env)
    return env


def build_agent(cfg: dict, env):
    """
    Build PPO agent.
    n_steps is per-environment, so effective batch = n_steps * n_envs
    """
    device   = get_device()
    n_envs   = cfg["training"]["n_envs"]
    n_steps  = cfg["training"]["n_steps"]

    effective_batch = n_steps * n_envs

    agent = PPO(
        policy          = "MlpPolicy",
        env             = env,
        learning_rate   = cfg["training"]["learning_rate"],
        n_steps         = cfg["training"]["n_steps"],
        batch_size      = cfg["training"]["batch_size"],
        n_epochs        = cfg["training"]["n_epochs"],
        gamma           = cfg["training"]["gamma"],
        tensorboard_log = cfg["training"]["log_dir"],
        device          = device,
        verbose         = 1
    )

    print("\n--- Agent Summary ---")
    print(f"  Algorithm        : PPO")
    print(f"  Policy           : MlpPolicy")
    print(f"  Device           : {device}")
    print(f"  Parallel envs    : {n_envs}")
    print(f"  Steps per env    : {n_steps}")
    print(f"  Effective batch  : {effective_batch:,}  ({n_steps} × {n_envs})")
    print(f"  Batch size       : {cfg['training']['batch_size']}")
    print(f"  Learning rate    : {cfg['training']['learning_rate']}")
    print(f"  Gamma            : {cfg['training']['gamma']}")
    print(f"  Total timesteps  : {cfg['training']['total_timesteps']:,}")
    print("---------------------\n")

    return agent


def load_agent(checkpoint_path: str, env):
    """Load a saved model for evaluation or continued training."""
    print(f"📂 Loading model from: {checkpoint_path}")
    agent = PPO.load(checkpoint_path, env=env)
    return agent