import os
import sys
from pathlib import Path
import torch
import h5py

"""
Run in terminal from the repository root:
python3 -m scripts.extract_demo_dataset
"""

# Determine absolute pathing relative to this script's position
ROOT = Path(__file__).resolve().parent.parent
MASTER_H5_PATH = "/Data/torchsig_impaired-2.0.0/data.h5"  # absolute server path
OUTPUT_DIR = ROOT / "data"
DEMO_H5_PATH = OUTPUT_DIR / "demo_dataset_small.h5"

TOTAL_SAMPLES = 60000
DEMO_SIZE = 40
SEED = 42

# --- ENVIRONMENT GUARD CHECK ---
if not os.path.exists(MASTER_H5_PATH):
    print("="*80)
    print("[ENVIRONMENT NOTICE] REPRODUCTION DATASET GENERATION SKIPPED")
    print("="*80)
    print(f"Reason: Master cluster database not found at: {MASTER_H5_PATH}")
    print("\nThis script is included for reproducible research purposes and is intended to")
    print("be executed on the central compute cluster environment.")
    print("\nTo run the local evaluation and visualization notebooks, please use the")
    print("pre-compiled 'sample_test_set.h5' asset already provided in the repository.")
    print("="*80)
    sys.exit(0)  # Exit cleanly without throwing a disruptive traceback error

# Ensure output target directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*80)
print("[INITIALIZING] DETERMINISTIC RECONSTRUCTION OF TEST DATA PARTITION")
print("="*80)

# 1. Reproduce the exact PyTorch random_split indexing pattern
generator = torch.Generator().manual_seed(SEED)
shuffled_indices = torch.randperm(TOTAL_SAMPLES, generator=generator).tolist()

train_size = int(TOTAL_SAMPLES * 0.8)  # 48,000
test_indices = shuffled_indices[train_size:]  # 12,000 remaining test indices

# Isolate the evaluation targets for our demo repository assets
demo_target_indices = test_indices[:DEMO_SIZE]
print(f"[INFO] Successfully isolated {len(demo_target_indices)} deterministic evaluation indices.")

# 2. Extract and match binary structure from the master database file
print(f"[PROCESS] Accessing master cluster HDF5 array: {MASTER_H5_PATH}")

with h5py.File(MASTER_H5_PATH, "r") as src_h5, h5py.File(DEMO_H5_PATH, "w") as dst_h5:
    # Gather keys using the class configuration sorting algorithm
    master_keys = sorted(list(src_h5.keys()), key=lambda x: int(x))
    
    for local_demo_idx, global_idx in enumerate(demo_target_indices):
        master_key = master_keys[global_idx]
        
        # Mirror the exact group paths so your Dataset loader class works natively
        src_h5.copy(master_key, dst_h5, name=master_key)
        
        # Incremental progress print for visual feedback
        if (local_demo_idx + 1) % 10 == 0 or (local_demo_idx + 1) == DEMO_SIZE:
            print(f"   Processed [{local_demo_idx + 1}/{DEMO_SIZE}] binary data blocks safely.")

print("="*80)
print("[SUCCESS] DEMO DATASET ASSET GENERATED SUCCESSFULLY")
print("="*80)
print(f"Target HDF5 Output Data Array : {DEMO_H5_PATH} ({os.path.getsize(DEMO_H5_PATH)/(1024*1024):.2f} MB)")
print("You can now transfer this file locally to populate your open-source project repository.")