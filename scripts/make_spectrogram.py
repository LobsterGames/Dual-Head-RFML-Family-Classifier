
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Import your custom data pipeline structure
from src.dataset import WidebandRFDataset

"""
Run in terminal from the repository root:
python3 -m scripts.make_spectrogram
"""

ROOT = Path(__file__).resolve().parent.parent

TARGET_INDEX = 0  # Replace with any index from your CSV, 0-39 for sample dataset, use specific global index value for full results csv  

IMAGE_OUPUT_NAME = "sample_result_spectrogram.png"

H5_PATH = ROOT / "data" / "sample_test_set.h5"

CSV_PATH = ROOT / "data" / "sample_results_full_training.csv"

IMAGE_DIR = ROOT / "results" / "images"



def plot_model_diagnostics(global_index, h5_path, csv_path):
    # 1. Load the Evaluation spreadsheet to pull model predictions
    print(f"Reading evaluation logs from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Isolate the exact row matching our global index
    matching_rows = df[df["global_index"] == global_index]
    if matching_rows.empty:
        print(f"Error: Index {global_index} not found in {csv_path}. Run the eval loop first!")
        return
    row = matching_rows.iloc[-1]

      

    # 2. Pull the raw spectrogram from the HDF5 dataset
    dataset = WidebandRFDataset(h5_path=h5_path)
    spectrogram, _ = dataset[global_index]
    spec_np = spectrogram.squeeze().numpy()
    img_height, img_width = spec_np.shape
    
    # 3. Setup the Matplotlib Plot Layout
    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(spec_np, aspect='auto', cmap='viridis', origin='lower')
    fig.colorbar(im, ax=ax, label="Normalized Power (dB)")
    
    # 4. Draw the Ground Truth Box (RED)
    t_start, dur, c_freq, bw = row["true_x"], row["true_y"], row["true_w"], row["true_h"]

    tx_min = t_start
    # ADD + 0.5 SHIFT HERE TO MAP TO MATPLOTLIB CANVAS - not needed
    #ty_min = (c_freq + 0.5) - (bw / 2.0)  
    ty_min = c_freq - (bw/2.0)

    rect_true = patches.Rectangle(
        (tx_min * img_width, ty_min * img_height), dur * img_width, bw * img_height, 
        linewidth=2.5, edgecolor='red', facecolor='none', label=f"True Box (IoU: {row['box_iou']:.3f})"
    )
    ax.add_patch(rect_true)

    # 5. Draw the Model's Predicted Box (BLUE DASHED)
    p_start, p_dur, p_freq, p_bw = row["pred_x"], row["pred_y"], row["pred_w"], row["pred_h"]

    px_min = p_start
    # ADD + 0.5 SHIFT HERE AS WELL - not needed
    #ty_pred_min = (p_freq + 0.5) - (p_bw / 2.0)  
    ty_pred_min = p_freq - (p_bw/2)

    rect_pred = patches.Rectangle(
        (px_min * img_width, ty_pred_min * img_height), p_dur * img_width, p_bw * img_height, 
        linewidth=2.5, edgecolor='#00D2FF', linestyle='--', facecolor='none', label="Model Prediction"
    )
    ax.add_patch(rect_pred)
    
    scoreboard_text = "**Top 5 Model Classifications:**\n"
    for rank in range(1, 6):
        name = row[f"guess_{rank}_name"]
        prob = row[f"prob_{rank}"]
        
        if name == row["true_label_name"]:
            scoreboard_text += f"➔ {rank}. {name.upper()}: {prob:.2%}\n"
        else:
            scoreboard_text += f"    {rank}. {name}: {prob:.2%}\n"

    # Overlay the scoreboard text box onto the plot canvas safely
    props = dict(boxstyle='round,pad=0.5', facecolor='#1A1A24', alpha=0.85)
    
    # UPDATED FOR BOTTOM RIGHT PLACEMENT:
    ax.text(
        0.98, 0.05, scoreboard_text, transform=ax.transAxes, fontsize=10, color='white',
        horizontalalignment='right',  # Anchors the right edge of the box to 0.98
        verticalalignment='bottom',    # Anchors the bottom edge of the box to 0.05
        bbox=props, fontfamily='monospace'
    )
    
    # 7. Labels and Titles
    ax.set_title(
        f"Global Index: {global_index} | True Class: {row['true_label_name']}\nModel Top-1 Guess: {row['guess_1_name']} ({row['prob_1']:.1%})", 
        fontsize=14, pad=12
    )
    ax.set_xlabel("Time (Bins / Samples)")
    ax.set_ylabel("Frequency (Channels / Bins)")
    ax.legend(loc="upper right", framealpha=0.9)
    
    # Save diagnostic view
    output_filename = f"index_{global_index}_{IMAGE_OUPUT_NAME}"
    plt.savefig(IMAGE_DIR / output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Diagnostic image compiled successfully: {output_filename}")

if __name__ == "__main__":
    plot_model_diagnostics(TARGET_INDEX, H5_PATH, CSV_PATH)