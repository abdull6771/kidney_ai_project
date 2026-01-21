import torch
import numpy as np
import nibabel as nib
from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, ScaleIntensityRanged, EnsureTyped
)
from config import *

# Load Model
model = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=3,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
    norm="batch",
).to(DEVICE)

model_path = os.path.join(MODEL_DIR, MODEL_NAME)
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    print("✅ Model loaded successfully.")
else:
    print("⚠️ Warning: No trained model found. Run train.py first.")

# Preprocessing for Inference (Same as val but no labels needed)
preprocess = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    Orientationd(keys=["image"], axcodes="RAS"),
    Spacingd(keys=["image"], pixdim=(1.5, 1.5, 2.0), mode="bilinear"),
    ScaleIntensityRanged(
        keys=["image"], a_min=-175, a_max=250, 
        b_min=0.0, b_max=1.0, clip=True
    ),
    EnsureTyped(keys=["image"]),
])

def run_inference(file_path):
    """
    Runs 3D inference on a NIfTI file.
    Returns: The NIfTI image object of the mask.
    """
    # 1. Prepare Data
    data = {"image": file_path}
    data = preprocess(data)
    inputs = data["image"].unsqueeze(0).to(DEVICE)

    # 2. Run Inference
    with torch.no_grad():
        output = sliding_window_inference(inputs, ROI_SIZE, 4, model)
        output = torch.argmax(output, dim=1).detach().cpu().numpy() # [B, D, H, W]
    
    # 3. Get Data
    mask_data = output[0].astype(np.uint8)
    img_data = data["image"][0].cpu().numpy() # [C, D, H, W] -> [D, H, W] (since C=1)
    
    return mask_data, img_data