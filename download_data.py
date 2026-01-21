import os
import json
import requests
import shutil
import argparse
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# Configuration
# Try multiple potential URLs for the dataset manifest
KITS_JSON_URLS = [
    "https://raw.githubusercontent.com/neheller/kits19/master/data/kits.json",
    "https://raw.githubusercontent.com/neheller/kits19/main/data/kits.json",
    "https://raw.githubusercontent.com/neheller/kits19/master/kits.json",
    "https://raw.githubusercontent.com/neheller/kits19/main/kits.json",
]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE_DIR, "data")
IMAGES_TR = os.path.join(DATA_ROOT, "imagesTr")
LABELS_TR = os.path.join(DATA_ROOT, "labelsTr")

def create_dirs():
    """Create the project folder structure."""
    os.makedirs(IMAGES_TR, exist_ok=True)
    os.makedirs(LABELS_TR, exist_ok=True)
    print(f"📂 Directories created at: {DATA_ROOT}")

def download_file(url, dest_path, desc):
    """Downloads a file with a progress bar."""
    if os.path.exists(dest_path):
        print(f"✅ Exists: {desc}")
        return

    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024  # 1 Kibibyte

        with open(dest_path, 'wb') as file, tqdm(
            desc=desc,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(block_size):
                bar.update(len(data))
                file.write(data)
    except Exception as e:
        # If download fails, remove partial file
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise e

def process_case(case_data):
    """
    Downloads and restructures a single case.
    case_data: Dict containing 'case_id'
    """
    case_id = case_data['case_id']  # e.g., "case_00000"
    case_num = int(case_id.split('_')[-1])
    
    # 1. Define paths
    # We rename to standard format: kidney_00000.nii.gz
    img_filename = f"{case_id}.nii.gz"
    seg_filename = f"{case_id}.nii.gz"
    
    img_path = os.path.join(IMAGES_TR, img_filename)
    seg_path = os.path.join(LABELS_TR, seg_filename)

    # 2. Download Imaging
    try:
        # Imaging URL pattern from starter_code/get_imaging.py
        # https://kits19.sfo2.digitaloceanspaces.com/master_00000.nii.gz
        img_url = f"https://kits19.sfo2.digitaloceanspaces.com/master_{case_num:05d}.nii.gz"
        
        # Download Image
        if not os.path.exists(img_path):
            download_file(img_url, img_path, f"⬇️ {case_id} Image")
        
        # 3. Download Segmentation (Label)
        # Segmentation is hosted in the git repo directly
        # https://raw.githubusercontent.com/neheller/kits19/master/data/case_00000/segmentation.nii.gz
        seg_url = f"https://raw.githubusercontent.com/neheller/kits19/master/data/{case_id}/segmentation.nii.gz"
        
        if not os.path.exists(seg_path):
            try:
                # We verify if segmentation exists (it should for training cases 0-209)
                download_file(seg_url, seg_path, f"⬇️ {case_id} Label")
            except Exception as e:
                # If 404, maybe it's a test case or missing
                print(f"⚠️ Could not download label for {case_id}: {e}")

    except Exception as e:
        print(f"❌ Error processing {case_id}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Download KiTS19 Dataset subset")
    parser.add_argument("--limit", type=int, default=10, help="Number of patients to download (default: 10)")
    args = parser.parse_args()

    create_dirs()

    print("⏳ Fetching dataset manifest...")
    kits_data = None
    
    # Try multiple URLs
    for url in KITS_JSON_URLS:
        try:
            print(f"   Trying: {url}")
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            try:
                # Try parsing as standard JSON first
                kits_data = response.json()
            except json.JSONDecodeError:
                # Fallback to JSON Lines (if strictly needed, though debug showed list)
                kits_data = []
                for line in response.text.strip().split('\n'):
                    if line.strip():
                        kits_data.append(json.loads(line))
            
            if not isinstance(kits_data, list):
                print("   ❌ Manifest is not a list.")
                kits_data = None
                continue

            print(f"✅ Successfully fetched manifest ({len(kits_data)} cases)")
            if len(kits_data) > 0:
                print(f"   First case keys: {list(kits_data[0].keys())}")
            break
        except requests.exceptions.RequestException as e:
            print(f"   ❌ Failed: {e}")
            continue
        except Exception as e:
            print(f"   ❌ Error parsing: {e}")
            continue
    
    if not kits_data:
        print("\n❌ Could not fetch manifest from any source.")
        print("ℹ️  The KiTS19 dataset repository structure may have changed.")
        print("ℹ️  Please visit: https://github.com/neheller/kits19")
        print("ℹ️  Or use the official download instructions from the KiTS19 challenge.")
        return

    # Filter only cases likely to have segmentations (Cases 00000 - 00209 are training set in KiTS19)
    # The kits.json seems to contain 210 cases, which matches the training set size.
    training_cases = kits_data
    
    # Apply limit
    cases_to_download = training_cases[:args.limit]
    print(f"🚀 Starting download for {len(cases_to_download)} cases...")

    # Download in parallel (faster)
    # Using 2 workers to be polite to the server
    with ThreadPoolExecutor(max_workers=2) as executor:
        executor.map(process_case, cases_to_download)

    print("\n🎉 Download Complete!")
    print(f"   Images: {len(os.listdir(IMAGES_TR))}")
    print(f"   Labels: {len(os.listdir(LABELS_TR))}")
    print("\nNext Step: Run 'python train.py' to start training.")

if __name__ == "__main__":
    main()