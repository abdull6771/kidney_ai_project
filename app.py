import shutil
import uvicorn
import numpy as np
import nibabel as nib
from fastapi import FastAPI, UploadFile, File
from inference import run_inference
from config import *

app = FastAPI(title="Kidney Tumor AI API")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1. Save uploaded file
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb+") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 2. Run Inference
    try:
        mask_array, img_array = run_inference(file_path)
        
        # Calculate Volume for Report
        voxel_vol = 1.5 * 1.5 * 2.0 # based on Spacingd in inference
        tumor_voxels = np.sum(mask_array == 2)
        tumor_vol_cc = (tumor_voxels * voxel_vol) / 1000.0

        # Save result for download/visualization
        # 1. Prediction Mask
        result_path = os.path.join(UPLOAD_DIR, f"pred_{file.filename}")
        ni_mask = nib.Nifti1Image(mask_array, affine=np.eye(4))
        nib.save(ni_mask, result_path)

        # 2. Resampled Image (for alignment in dashboard)
        resampled_img_path = os.path.join(UPLOAD_DIR, f"resampled_{file.filename}")
        ni_img = nib.Nifti1Image(img_array, affine=np.eye(4))
        nib.save(ni_img, resampled_img_path)

        return {
            "status": "success", 
            "result_path": result_path,
            "resampled_path": resampled_img_path,
            "report": {
                "kidney_detected": bool(np.sum(mask_array == 1) > 0),
                "tumor_detected": bool(tumor_voxels > 0),
                "tumor_volume_cc": round(tumor_vol_cc, 2)
            }
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)