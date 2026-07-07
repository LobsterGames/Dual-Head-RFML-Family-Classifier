from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights
import numpy as np
import pandas as pd


#Import the data structure
from src.dataset import WidebandRFDataset

"""
Run in terminal from the repository root:
python3 -m scripts.evaluate
"""

ROOT = Path(__file__).resolve().parent.parent

CSV_OUTPUT_NAME = "sample_results.csv"

H5_PATH = ROOT / "data" / "sample_test_set.h5"

WEIGHTS_PATH = ROOT / "models" / "model_weights.pth"

DATA_DIR = ROOT / "data"



MODULATION_FAMILY_MAP = {
    # --- ASK Family ---
    "ook": "ask", "4ask": "ask", "8ask": "ask", "16ask": "ask", "32ask": "ask", "64ask": "ask",
    
    # --- PSK Family ---
    "bpsk": "psk", "qpsk": "psk", "8psk": "psk", "16psk": "psk", "32psk": "psk", "64psk": "psk",
    
    # --- QAM Family ---
    "16qam": "qam", "32qam": "qam", "32qam_cross": "qam", "64qam": "qam", 
    "128qam_cross": "qam", "256qam": "qam", "512qam_cross": "qam", "1024qam": "qam",
    
    # --- Standard FSK Family ---
    "2fsk": "fsk", "4fsk": "fsk", "8fsk": "fsk", "16fsk": "fsk",
    
    # --- Continuous Phase Family (MSK / GMSK / GFSK) ---
    "2msk": "msk_gfsk", "4msk": "msk_gfsk", "8msk": "msk_gfsk", "16msk": "msk_gfsk",
    "2gmsk": "msk_gfsk", "4gmsk": "msk_gfsk", "8gmsk": "msk_gfsk", "16gmsk": "msk_gfsk",
    "2gfsk": "msk_gfsk", "4gfsk": "msk_gfsk", "8gfsk": "msk_gfsk", "16gfsk": "msk_gfsk",
    
    # --- OFDM Family ---
    "ofdm-64": "ofdm", "ofdm-72": "ofdm", "ofdm-128": "ofdm", "ofdm-180": "ofdm", 
    "ofdm-256": "ofdm", "ofdm-300": "ofdm", "ofdm-512": "ofdm", "ofdm-600": "ofdm", 
    "ofdm-900": "ofdm", "ofdm-1024": "ofdm", "ofdm-1200": "ofdm", "ofdm-2048": "ofdm",
    
    # --- Analog AM Family ---
    "am-dsb": "am", "am-dsb-sc": "am", "am-lsb": "am", "am-usb": "am",
    
    # --- Analog FM Family ---
    "fm": "fm",
    
    # --- Linear Frequency Modulation / Chirp Family ---
    "chirpss": "chirp_lfm", "lfm_data": "chirp_lfm", "lfm_radar": "chirp_lfm",
    
    # --- Pulse Position Modulation Family ---
    "2ppm": "ppm", "4ppm": "ppm", "8ppm": "ppm",
    
    # --- Pure Tone ---
    "tone": "tone"
}

# Generate a clean list of unique family names for your new classification head
FAMILY_CLASSES = sorted(list(set(MODULATION_FAMILY_MAP.values())))
# Output: ['am', 'ask', 'chirp_lfm', 'fm', 'fsk', 'msk_gfsk', 'ofdm', 'ppm', 'psk', 'qam', 'tone']
# Total: 11 distinct target classes!


class ResNet18DualHead(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)

        #map 1 channel spectrogram cleanly up to 3 channels
        self.input_adapter = nn.Conv2d(1,3,kernel_size=1, bias=False)

        #scales raw db values smoothly for imagenet weights
        self.bn = nn.BatchNorm2d(3)

        #Extract input feature size entering the original final layers
        num_features = self.backbone.fc.in_features

        #Remove the original classification layer by replacing it with a pass through identity layer
        self.backbone.fc = nn.Identity()

        #Add the multi task heads onto the resnet backbone features
        self.class_head = nn.Linear(num_features, num_classes)
        self.box_head = nn.Linear(num_features, 4)

    def forward(self, x):
        #extract deep features through the ResNEt body
        features = self.backbone(self.bn(self.input_adapter(x)))

        #fork the features into the independent task pipelines
        logits = self.class_head(features)
        boxes = torch.sigmoid(self.box_head(features))
        return logits, boxes

    

def calculate_iou(boxA, boxB):
    # Map from your model's native format: [time_start, duration, center_freq, bandwidth]
    t_start_A, dur_A, c_freq_A, bw_A = boxA
    t_start_B, dur_B, c_freq_B, bw_B = boxB
    
    # Convert Time Axis (X) directly to minimum and maximum corners
    ax_min = t_start_A
    ax_max = t_start_A + dur_A
    bx_min = t_start_B
    bx_max = t_start_B + dur_B
    
    # Convert Frequency Axis (Y) from center to minimum and maximum corners
    ay_min = c_freq_A - (bw_A / 2.0)
    ay_max = c_freq_A + (bw_A / 2.0)
    by_min = c_freq_B - (bw_B / 2.0)
    by_max = c_freq_B + (bw_B / 2.0)

    # Determine overlapping coordinates
    x_left = max(ax_min, bx_min)
    y_top = max(ay_min, by_min)
    x_right = min(ax_max, bx_max)
    y_bottom = min(ay_max, by_max)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    boxA_area = dur_A * bw_A
    boxB_area = dur_B * bw_B
    
    iou = intersection_area / float(boxA_area + boxB_area - intersection_area)
    return iou

def evaluate_and_generate_csv(weights_path=WEIGHTS_PATH):
    # device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation engine active. Running on device: {device}")
    
    #rebuild data pipeline
    dataset = WidebandRFDataset(h5_path=H5_PATH)
    #split into a training set and validation set (80/20 rule)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    #spin up data loaders (batch size 16 balancing vram constraints)
    #train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2, drop_last=True)
    #test_loader = DataLoader(val_dataset, batch_size= 16, shuffle=False, num_workers=2)
    #print(f"Data split finalized: {train_size} training items, {val_size} validation items.")

    test_loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=2 )

    model = ResNet18DualHead(num_classes=11).to(device)

    print(f"Loading trained weights from {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))

    model.eval()

    results = []
    correct = []
    sample_counter = 0

    print("Evaluating model and extracting classifications + localizations")


    #eval loop
    with torch.no_grad():
        for spectrograms, (true_labels, true_boxes) in test_loader:
            spectrograms = spectrograms.to(device)

            #forward pass
            pred_logits, pred_boxes = model(spectrograms)


            #convert raw logits into clean probabilities
            pred_probs = torch.softmax(pred_logits, dim=1)

            # extract both probability values and class indices
            top5_probs, top5_indices = torch.topk(pred_probs, k=5, dim=1)

            #push everything smoothly to cpu for spreadsheet writing
            top5_probs = top5_probs.cpu().numpy()
            top5_indices = top5_indices.cpu().numpy()
            true_labels = true_labels.cpu().numpy()
            pred_boxes = pred_boxes.cpu().numpy()
            true_boxes = true_boxes.cpu().numpy()

            #process sample by sample inside the batch
            for i in range(len(true_labels)):
                p_box = pred_boxes[i]
                t_box = true_boxes[i]

                #calculate sample-level mathematical msa and visual iou
                row_mse = np.mean((p_box - t_box)**2)
                row_iou = calculate_iou(p_box, t_box)

                #extract true global index
                global_idx = sample_counter
                sample_counter += 1

                # Fetching the integer representations
                t_lbl = int(true_labels[i])
                g1, g2, g3, g4, g5 = [int(x) for x in top5_indices[i]]


                #k guess binary result for 1-5
                guess_list = [FAMILY_CLASSES[g1], FAMILY_CLASSES[g2], FAMILY_CLASSES[g3], FAMILY_CLASSES[g4], FAMILY_CLASSES[g5]]
                guess_outcomes = [1 if FAMILY_CLASSES[t_lbl] in guess_list[:k] else 0 for k in range(1,6)]
                correct.append(1 if FAMILY_CLASSES[t_lbl] == guess_list[0] else 0)

                #iou metrics
                iou_0_met = 1 if row_iou > 0.00 else 0
                iou_50_met = 1 if row_iou > 0.50 else 0
                iou_75_met = 1 if row_iou > 0.75 else 0

                


                #append a clean disctionary representing a single spreadsheet row
                results.append({
                    "global_index": int(global_idx), 
                    "true_label": t_lbl,
                    "true_label_name": FAMILY_CLASSES[t_lbl],
                    
                    #leaves guesses with their exact confidence probabilities and the k binary result
                    "guess_1_name": FAMILY_CLASSES[g1], "correct_within_1":guess_outcomes[0], "prob_1": float(top5_probs[i][0]),
                    "guess_2_name": FAMILY_CLASSES[g2], "correct_within_2":guess_outcomes[1], "prob_2": float(top5_probs[i][1]),
                    "guess_3_name": FAMILY_CLASSES[g3], "correct_within_3":guess_outcomes[2], "prob_3": float(top5_probs[i][2]),
                    "guess_4_name": FAMILY_CLASSES[g4], "correct_within_4":guess_outcomes[3], "prob_4": float(top5_probs[i][3]),
                    "guess_5_name": FAMILY_CLASSES[g5], "correct_within_5":guess_outcomes[4], "prob_5": float(top5_probs[i][4]),

                    # Retaining original integers for sorting/confusion matrix usage later
                    "guess_1": g1, "guess_2": g2, "guess_3": g3, "guess_4": g4, "guess_5": g5,
                    
                    "true_x": float(t_box[0]), "true_y": float(t_box[1]), 
                    "true_w": float(t_box[2]), "true_h": float(t_box[3]),
                    "pred_x": float(p_box[0]), "pred_y": float(p_box[1]), 
                    "pred_w": float(p_box[2]), "pred_h": float(p_box[3]),
                    "box_mse": float(row_mse),
                    "box_iou": float(row_iou), 
                    "iou_above_0": float(iou_0_met) , "iou_above_50": float(iou_50_met), "iou_above_75": float(iou_75_met)
                })

    print("compiling rows into dataframe")
    df = pd.DataFrame(results)

    df.to_csv(DATA_DIR / CSV_OUTPUT_NAME, index=False)
    print(f"Success! Evaluation file compiles and saved to {CSV_OUTPUT_NAME}")
    print(f"Model Accuracy: {sum(correct)} / {len(correct)}, {(sum(correct) / len(correct)) * 100}%")

if __name__ == "__main__":
    evaluate_and_generate_csv()

