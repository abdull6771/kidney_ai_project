import os
import nibabel as nib
import glob
import argparse

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
IMAGES_TR = os.path.join(DATA_ROOT, "imagesTr")
LABELS_TR = os.path.join(DATA_ROOT, "labelsTr")

def check_files(directory):
    print(f"Checking files in {directory}...")
    files = glob.glob(os.path.join(directory, "*.nii.gz"))
    corrupted = []
    for f in files:
        try:
            # nib.load is lazy, we need to read data to catch EOFError
            img = nib.load(f)
            # Reading the header is usually fine, reading data is where it fails if truncated
            _ = img.get_fdata()
        except Exception as e:
            print(f"❌ Corrupted: {os.path.basename(f)} - {e}")
            corrupted.append(f)
        else:
             print(f"✅ Valid: {os.path.basename(f)}")
    return corrupted

def main():
    print(f"🔎 Scanning for corrupted .nii.gz files in {DATA_ROOT}...")
    
    if not os.path.exists(IMAGES_TR) or not os.path.exists(LABELS_TR):
        print("Data directories not found.")
        return

    corrupted_imgs = check_files(IMAGES_TR)
    corrupted_lbls = check_files(LABELS_TR)
    
    all_corrupted = corrupted_imgs + corrupted_lbls
    
    if all_corrupted:
        print(f"\n🚨 Found {len(all_corrupted)} corrupted files.")
        for f in all_corrupted:
            print(f"   Deleting {f}...")
            os.remove(f)
        print("\n✨ Corrupted files deleted. Please run 'python download_data.py' again to re-download them correctly.")
    else:
        print("\n✅ All files verification passed. No corruption detected.")

if __name__ == "__main__":
    main()
