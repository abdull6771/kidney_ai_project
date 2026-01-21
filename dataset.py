import os
import glob
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
    RandCropByPosNegLabeld, RandFlipd, RandRotate90d, EnsureTyped,
    SpatialPadd
)
from monai.data import CacheDataset, DataLoader, ThreadDataLoader
from config import *

def get_transforms(mode="train"):
    """
    Returns the transformation pipeline for Training or Validation.
    """
    # Base transforms applied to everything
    base_transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(
            keys=["image"], a_min=-175, a_max=250, 
            b_min=0.0, b_max=1.0, clip=True
        ),
        CropForegroundd(keys=["image", "label"], source_key="image", allow_smaller=False), # Wait for SpatialPadd
        SpatialPadd(keys=["image", "label"], spatial_size=ROI_SIZE), # Ensure larger than crop size
    ]

    if mode == "train":
        train_augments = [
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=ROI_SIZE,
                pos=1, neg=1, num_samples=4,
                image_key="image", image_threshold=0,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
            EnsureTyped(keys=["image", "label"]),
        ]
        return Compose(base_transforms + train_augments)
    
    # Validation/Test transforms
    return Compose(base_transforms + [EnsureTyped(keys=["image", "label"])])

def pad_if_smaller(data, keys, spatial_size):
    """
    Manually pads the image/label if they are smaller than the ROI size.
    """
    padded_data = dict(data)
    for key in keys:
        img_shape = padded_data[key].shape[1:] # (C, H, W, D) -> (H, W, D)
        padding = []
        needs_padding = False
        
        # Check each dimension
        for i in range(3):
            diff = spatial_size[i] - img_shape[i]
            if diff > 0:
                needs_padding = True
                # Pad equally on both sides
                padding.append((diff // 2, diff - diff // 2))
            else:
                padding.append((0, 0))
        
        if needs_padding:
            # np.pad expects ((before_1, after_1), (before_2, after_2), ...)
            # We need to preserve the channel dimension (first one), so we pad (0,0) for it
            full_padding = [(0,0)] + padding 
            import numpy as np
            padded_data[key] = np.pad(padded_data[key], full_padding, mode='constant', constant_values=0)
            
    return padded_data

def get_loaders():
    """
    Prepares DataLoaders for the training loop.
    """
    images = sorted(glob.glob(os.path.join(DATA_DIR, "imagesTr", "*.nii.gz")))
    labels = sorted(glob.glob(os.path.join(DATA_DIR, "labelsTr", "*.nii.gz")))

    if not images:
        raise FileNotFoundError(f"No .nii.gz files found in {DATA_DIR}/imagesTr. Please add data.")

    data_dicts = [{"image": img, "label": lbl} for img, lbl in zip(images, labels)]
    
    # Split 80/20
    train_files, val_files = data_dicts[:int(len(data_dicts)*0.8)], data_dicts[int(len(data_dicts)*0.8):]

    train_ds = CacheDataset(data=train_files, transform=get_transforms("train"), cache_rate=0.5)
    train_loader = ThreadDataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    val_ds = CacheDataset(data=val_files, transform=get_transforms("val"), cache_rate=0.5)
    val_loader = ThreadDataLoader(val_ds, batch_size=1, num_workers=NUM_WORKERS)

    return train_loader, val_loader