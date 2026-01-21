import torch
import torch.nn as nn
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.data import decollate_batch
from config import *
from dataset import get_loaders

def main():
    print(f"🚀 Starting Training on device: {DEVICE}")
    train_loader, val_loader = get_loaders()

    # 1. Define Model
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=3, # 0: Bg, 1: Kidney, 2: Tumor
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm="batch",
    ).to(DEVICE)

    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    best_metric = -1
    best_metric_epoch = -1

    # 2. Training Loop
    for epoch in range(MAX_EPOCHS):
        model.train()
        epoch_loss = 0
        step = 0
        
        for batch_data in train_loader:
            step += 1
            inputs, labels = batch_data["image"].to(DEVICE), batch_data["label"].to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch + 1}/{MAX_EPOCHS}, Loss: {epoch_loss / step:.4f}")

        # 3. Validation
        if (epoch + 1) % VAL_INTERVAL == 0:
            model.eval()
            with torch.no_grad():
                for val_data in val_loader:
                    val_inputs, val_labels = val_data["image"].to(DEVICE), val_data["label"].to(DEVICE)
                    val_outputs = sliding_window_inference(
                        val_inputs, ROI_SIZE, 4, model
                    )
                    # Convert to one-hot for metric calculation
                    val_outputs = [i for i in decollate_batch(val_outputs)]
                    val_labels = [i for i in decollate_batch(val_labels)]
                    # Compute metric for current iteration
                    dice_metric(y_pred=val_outputs, y=val_labels)
                
                # Aggregate the final mean dice result
                metric = dice_metric.aggregate().item()
                dice_metric.reset()

                if metric > best_metric:
                    best_metric = metric
                    best_metric_epoch = epoch + 1
                    save_path = os.path.join(MODEL_DIR, MODEL_NAME)
                    torch.save(model.state_dict(), save_path)
                    print(f"✅ New Best Metric: {metric:.4f} at epoch {best_metric_epoch}")
                else:
                    print(f"Current Metric: {metric:.4f} (Best: {best_metric:.4f})")

if __name__ == "__main__":
    main()