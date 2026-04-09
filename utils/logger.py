# utils/logger.py

import os
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback
)


class TrainingCallback(BaseCallback):
    """
    Custom callback that runs after every rollout.
    Prints a clean summary so you can monitor training
    in the terminal without opening TensorBoard.
    """

    def __init__(self, log_freq: int = 2048, verbose: int = 1):
        super(TrainingCallback, self).__init__(verbose)
        self.log_freq      = log_freq
        self.episode_count = 0
        self.best_reward   = -float("inf")

    def _on_step(self) -> bool:
        # Check if any episode finished this step
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_count += 1
                ep_reward = info["episode"]["r"]
                ep_length = info["episode"]["l"]

                # Track best reward seen so far
                if ep_reward > self.best_reward:
                    self.best_reward = ep_reward

                if self.episode_count % 10 == 0:
                    print(
                        f"  🚗 Episode {self.episode_count:5d} | "
                        f"Reward: {ep_reward:8.2f} | "
                        f"Length: {ep_length:5d} | "
                        f"Best: {self.best_reward:8.2f} | "
                        f"Timesteps: {self.num_timesteps:>8,}"
                    )
        return True  # returning False would stop training


def build_callbacks(cfg: dict, eval_env):
    """
    Assemble all callbacks for the training run.

    3 callbacks:
    1. CheckpointCallback  — saves model every N steps
    2. EvalCallback        — runs evaluation episodes, saves best model
    3. TrainingCallback    — our custom console logger
    """

    # 1. Save a checkpoint every N timesteps
    checkpoint_cb = CheckpointCallback(
        save_freq      = cfg["training"]["checkpoint_freq"],
        save_path      = cfg["training"]["checkpoint_dir"],
        name_prefix    = "ppo_driving",
        verbose        = 1
    )

    # 2. Evaluate periodically and save the best model seen
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path = cfg["training"]["checkpoint_dir"],
        log_path             = cfg["training"]["log_dir"],
        eval_freq            = cfg["training"]["checkpoint_freq"],
        n_eval_episodes      = cfg["evaluation"]["n_eval_episodes"],
        deterministic        = True,
        verbose              = 1
    )

    # 3. Our custom console printer
    training_cb = TrainingCallback(log_freq=2048)

    return [checkpoint_cb, eval_cb, training_cb]