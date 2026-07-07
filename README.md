# Multi-Head ResNet-18 Deep Learning RF Signal Classifier

An advanced deep learning pipeline designed to perform joint modulation classification and parameter regression on radio frequency (RF) waveforms. Utilizing a modified **ResNet-18 dual-head architecture**, this model ingests raw complex IQ signal arrays, classifies them into distinct modulation signal families, and performs bounding-box regression to isolate temporal and frequency boundaries.

---

## Project Highlights
* **Dual-Head Architecture:** A single ResNet-18 backbone split into two distinct output layers: a classification head for signal modulation family identification, and a regression head for bounding-box prediction (start time, duration, center frequency, and bandwidth).
* **Robust Dataset Foundation:** Trained on heavily impaired synthetic signals generated via `TorchSig`, introducing real-world physical anomalies including phase noise, frequency offsets, and multi-path fading.
* **Plug-and-Play Demo:** Includes a pre-sliced 40-index test cohort and fully trained model weights, allowing immediate local evaluation without requiring full cluster infrastructure access.

---

## Repository Structure

```text
resnet18_dualhead_project/
├── data/
│   ├── sample_test_set.h5              # 40-index deterministic sample array (~82 MB)
│   └── sample_results_full_training.csv # Reference metrics from the baseline model
├── models/
│   └── model_weights.pth               # Pre-trained dual-head ResNet-18 weights (~43 MB)
├── results/
│   ├── images/                         # Diagnostic confusion matrices & performance plots
│   ├── full_results.csv                # Complete output prediction data logs
│   └── training_log                    # Historical epoch loss and validation printouts
├── scripts/
│   ├── evaluate.py                     # Runs local evaluation loop using the demo assets
│   ├── extract_demo_dataset.py         # Cluster-side script used to slice the master H5 file
│   ├── make_spectrogram.py             # Converts raw IQ data blocks into visual arrays
│   └── train.py                        # Central backbone model training pipeline script
├── src/
│   ├── __init__.py                     # Package configuration file
│   └── dataset.py                      # Custom PyTorch Dataset class for parsing IQ structures
├── .gitignore                          # Rules preventing tracking of binary system caches
└── README.md                           # Project documentation
```

---

## Getting Started & Quick Evaluation

To allow third-party users and researchers to review this project without downloading the full multi-gigabyte dataset, this repository provides a plug-and-play evaluation pipeline out of the box.

### Prerequisites
Ensure you have the core scientific stack installed:
```bash
pip install torch h5py pandas numpy matplotlib
```

### Run the Evaluation Demo
To load the pre-trained weights (`models/model_weights.pth`) against the compact sample dataset (`data/sample_test_set.h5`) and analyze the model's accuracy, run the evaluation script from the repository root:

```bash
python3 -m scripts.evaluate
```

This will run inferences on the sample data blocks, log accuracy metrics, and generate localized performance outputs inside your terminal.

---

## Model Performance Visualization

The dual-head architecture learns to isolate hidden signals out of wideband background static. Below is an evaluation diagnostic tracking a representative signal:

![RF Signal Detection & Parameter Regression](results/images/diagnosticV4_index_35148_chirp_lfm.png)
*Figure 1: The model successfully tracks the temporal bounds (X-axis) and isolates the modulation family despite heavy channel impairments.*

Detailed training logs, loss curves, and cumulative accuracy matrices are permanently archived for review inside the `/results` folder.

---

## Reproducible Research Notice
The script `scripts/extract_demo_dataset.py` is included to maintain complete pipeline transparency. It shows the deterministic random seeding pattern used to isolate our 40-sample test cohort from the central server cluster volume (`/Data/torchsig_impaired-2.0.0/data.h5`). 

Because third-party users will not have access to the absolute pathing of the master cluster filesystem, running that specific extraction script locally will trigger a clean environment notice and default users to the provided local assets.