from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from torch.optim.lr_scheduler import CosineAnnealingLR

#Import the data structure
from src.dataset import WidebandRFDataset

"""
Run in terminal from the repository root:
python3 -m scripts.train
"""

ROOT = Path(__file__).resolve().parent.parent

SAMPLE_WEIGHTS_NAME = "sample_weights.pth" 

H5_PATH = ROOT / "data" / "sample_test_set.h5" #Using only the sample data to train will yield a much lower accuracy than the 60000 index datset (48000 training, 12000 testing)

RESULTS_DIR = ROOT / "results"

WEIGHTS_DIR = ROOT / "models"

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

class AutomaticMultiTaskLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # Two learnable log-variance parameters (one for class, one for box)
        self.log_vars = nn.Parameter(torch.tensor([0.0,-5.0]))

        # Array position matches: [0, 1, 2, FSK=3, CPM=4, OFDM=5, 6, 7, 8, PPM=9, 10]
        # We heavily weight Class 3 and Class 9 to force the weights to adapt
        custom_weights = torch.tensor([1.0, 1.0, 1.0, 3.5, 1.0, 1.0, 1.0, 1.0, 1.0, 2.5, 1.0])
        self.register_buffer('class_weights', custom_weights)

        self.loss_fn_ce = nn.CrossEntropyLoss(weight=custom_weights)
        self.loss_fn_mse = nn.MSELoss()

    def forward(self, pred_logits, true_labels, pred_boxes, true_boxes):

        
        loss_ce = self.loss_fn_ce(pred_logits, true_labels)
        loss_mse = self.loss_fn_mse(pred_boxes, true_boxes)

        # Precision weighting math: exp(-log_var) behaves like 1 / (sigma^2)
        precision1 = torch.exp(-self.log_vars[0])
        precision2 = torch.exp(-self.log_vars[1])

        # Balanced formula: balances magnitudes and adds a penalty for guessing too high
        balanced_loss = (precision1 * loss_ce + 0.5 * precision2 * loss_mse) + (self.log_vars[0] + 0.5 * self.log_vars[1])
        return balanced_loss, loss_ce, loss_mse


def train_model():
    # device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training engine active. Running on device: {device}")

    #Initialize the multi-task dataset
    print("Connecting data pipelines")
    dataset = WidebandRFDataset(h5_path=H5_PATH)

    #split into a training set and validation set (80/20 rule)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    #spin up data loaders (batch size 16 balancing vram constraints)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size= 16, shuffle=False, num_workers=4)
    print(f"Data split finalized: {train_size} training items, {val_size} validation items.")

    #Instantiate the dual head model
    model = ResNet18DualHead(num_classes=11).to(device)

    #instantiate the balancer and push to gpu
    loss_balancer = AutomaticMultiTaskLoss().to(device)

    #combine model params and loss params into the optimizer
    optimizer = optim.AdamW(
        list(model.parameters()) + list(loss_balancer.parameters()), 
        lr=0.0001
    )
    

    # core training loop execution
    epochs = 7
    print(f"\n Launching multi-task optimization look ({epochs} epochs)")
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs) #lr decreses with epochs

    for epoch in range(epochs):
        model.train()
        running_total_loss = 0.0
        running_class_loss = 0.0
        running_box_loss = 0.0

        for batch_idx, (spectrograms, (true_labels, true_boxes)) in enumerate(train_loader):
            #move inputs and all targets over to the active gpu
            spectrograms = spectrograms.to(device)
            true_labels = true_labels.to(device)
            true_boxes = true_boxes.to(device)

            #Clear out past lingering gradients
            optimizer.zero_grad()

            #forward pass: extract dual predictions form network fork
            pred_logits, pred_boxes = model(spectrograms)

            

            #combine tasks into a single master loss value
            total_loss, loss_class, loss_box = loss_balancer(pred_logits, true_labels, pred_boxes, true_boxes) 

            #backprop
            total_loss.backward()

            #step the weights along the optimization slope 
            optimizer.step()

            #record metrics for telemetry plotting
            running_total_loss += total_loss.item()
            running_class_loss += loss_class.item()
            running_box_loss += loss_box.item()

            #print an update step every 100 batches to track progress
            if (batch_idx + 1) % 100 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] Batch [{batch_idx + 1}/{len(train_loader)}]"
                      f"-> Total Loss: {total_loss.item():.4f} | "
                      f"Class Loss: {loss_class.item():.4f} | "
                      f"Box MSE: {loss_box.item():.4f}")
                
        #calculate epoch level average performance metrics
        epoch_total = running_total_loss / len(train_loader)
        epoch_class = running_class_loss / len(train_loader)
        epoch_box = running_box_loss / len(train_loader)

        print(f"\n=== Epoch {epoch+1} Summary ===")
        print(f"Average Total Loss : {epoch_total:.4f}")
        print(f"Average Class Loss : {epoch_class:.4f}")
        print(f"Average Box MSE    : {epoch_box:.4f}\n" + "-"*30)


        scheduler.step() #decreases lr


        if epoch >= 4:
            torch.save(model.state_dict(), WEIGHTS_DIR / f"checkpoint_{epoch}_{SAMPLE_WEIGHTS_NAME}")

    torch.save(model.state_dict(), WEIGHTS_DIR / SAMPLE_WEIGHTS_NAME)
    print(f"Success! Training cycle complete. Model saved as {SAMPLE_WEIGHTS_NAME}")

if __name__ == "__main__":
    train_model()