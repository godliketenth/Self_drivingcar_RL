# test_setup.py

import torch
import gymnasium
import stable_baselines3
import tensorboard

# MetaDrive version check (it doesn't expose __version__ directly)
try:
    import metadrive
    from metadrive.envs import MetaDriveEnv
    print("✅ MetaDrive             : Installed & importable")
except ImportError as e:
    print("❌ MetaDrive Error       :", e)

print("✅ Stable-Baselines3     :", stable_baselines3.__version__)
print("✅ PyTorch version       :", torch.__version__)
print("✅ Gymnasium version     :", gymnasium.__version__)
print("✅ CUDA available        :", torch.cuda.is_available())
print("✅ MPS available (Apple) :", torch.backends.mps.is_available())