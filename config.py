import os
import torch

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Training Hyperparameters
ROI_SIZE = (96, 96, 96)
BATCH_SIZE = 2
LR = 1e-4
MAX_EPOCHS = 50  # Reduced for demo; use 500+ for production
VAL_INTERVAL = 2
NUM_WORKERS = 4
SEED = 42

# Hardware
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model Config
MODEL_NAME = "kidney_unet_best.pth"