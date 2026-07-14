# utils/helpers.py

import yaml
import random
import numpy as np
import torch


def load_config(path: str = "configs/config.yaml") -> dict:
    """Load YAML config file and return as dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int) -> None:
    """
    Set seed across all libraries for reproducibility.
    This ensures your results can be reproduced exactly.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    print(f"🌱 Seed set to: {seed}")
    
def get_device() -> str:
    """
    Automatically detect best available device.
    Checks MPS (Apple Silicon) → CUDA → CPU in order.
    """
    if torch.backends.mps.is_available():
        device = "mps"
        print("🚀 Using Apple MPS (Metal Performance Shaders)")
    elif torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"🚀 Using GPU: {gpu_name}")
    else:
        device = "cpu"
        print("⚠️  No GPU found — using CPU")
    return device