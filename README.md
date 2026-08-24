 U-Net Implementation for Medical Image Segmentation

A complete PyTorch implementation of the U-Net architecture for binary image segmentation, specifically trained on the DRIVE dataset for blood vessel segmentation in retinal images.

## Table of Contents

- [Overview](#overview)
- [What is U-Net?](#what-is-u-net)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Evaluation](#evaluation)
- [Results](#results)
- [Key Features](#key-features)
- [Dependencies](#dependencies)
- [References](#references)

## Overview

This project implements a U-Net model for medical image segmentation tasks. The implementation includes:
- Complete data loading and augmentation pipeline
- U-Net model architecture with encoder-decoder structure
- Multiple loss functions (Dice Loss, Dice-BCE Loss)
- Full training and validation pipeline
- Comprehensive evaluation metrics
- Result visualization and comparison

The model is trained to segment blood vessels in retinal images from the DRIVE dataset.

## What is U-Net?

U-Net is a convolutional neural network architecture designed for biomedical image segmentation. It features:
- **Encoder-Decoder Structure**: Captures features at multiple scales
- **Skip Connections**: Preserves spatial information from encoder to decoder
- **Symmetric Design**: Equal number of downsampling and upsampling layers
- **Efficient Training**: Works well with limited training data

The name "U-Net" comes from its characteristic U-shaped architecture when visualized.

## Dataset

### DRIVE Dataset
- **Full Name**: Digital Retinal Images for Vessel Extraction
- **Purpose**: Blood vessel segmentation in retinal images
- **Image Size**: 512 × 512 pixels
- **Format**: 
  - Images: TIFF format
  - Ground Truth Masks: GIF format
- **Split**: Training (20 images) and Test (20 images)
- **Classes**: Binary segmentation (vessel vs. background)

**Dataset Structure:**
```
DRIVE/
├── training/
│   ├── images/       # 20 training images (.tif)
│   └── 1st_manual/   # 20 manual segmentations (.gif)
└── test/
    ├── images/       # 20 test images (.tif)
    └── 2nd_manual/   # 20 manual segmentations (.gif)
```

## Project Structure

```
UNet_Implementation_in_PyTorch.ipynb
├── Cell 1: Data Loading & Augmentation
│   ├── create_dir()
│   ├── load_data()
│   └── augment_data()
│
├── Cell 2: U-Net Model Architecture
│   ├── conv_block
│   ├── encoder_block
│   ├── decoder_block
│   └── build_unet()
│
├── Cell 3: Loss Functions
│   ├── dice_loss()
│   └── dice_bce_loss()
│
├── Cell 4: Utility Functions
│   ├── seeding()
│   ├── create_dir()
│   └── epoch_time()
│
├── Cell 5: Dataset Class
│   └── DriveDataset()
│
├── Cell 6: Training & Evaluation
│   ├── train()
│   ├── evaluate()
│   └── Main training loop
│
├── Cell 7: Testing & Metrics
│   ├── calculate_metrics()
│   ├── mask_parse()
│   └── Inference pipeline
│
└── Cell 8: Visualization
    └── display_results()
```

## Installation

### Prerequisites
- Python 3.7+
- CUDA-capable GPU (recommended) or CPU
- Kaggle account (to download the DRIVE dataset)

### Required Libraries
```bash
pip install torch torchvision
pip install numpy opencv-python
pip install albumentations
pip install scikit-learn
pip install matplotlib imageio tqdm
```

### Setup Steps

1. **Clone or Download the Notebook**
   ```bash
   # If using Kaggle Notebook environment
   # Simply run the notebook cells in order
   ```

2. **Prepare Dataset**
   - Download DRIVE dataset from [Kaggle](https://www.kaggle.com/datasets/cdeotte/retinal-vessel-blood-vessel-segmentation)
   - Place in appropriate directory path
   - Update data paths in the notebook

3. **Run Notebook Cells**
   - Execute cells sequentially from top to bottom
   - Ensure GPU is available for training

## Usage

### Data Augmentation

```python
# Load raw data
data_path = "/path/to/DRIVE"
(train_x, train_y), (test_x, test_y) = load_data(data_path)

# Augment and save
augment_data(train_x, train_y, "new_data/train/", augment=True)
augment_data(test_x, test_y, "new_data/test/", augment=False)
```

### Training the Model

```python
# Hyperparameters
batch_size = 2
num_epochs = 50
lr = 1e-4

# Initialize model
model = build_unet()
model = model.to(device)

# Train
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
loss_fn = lambda y_pred, y: dice_bce_loss(y_pred, y)

for epoch in range(num_epochs):
    train_loss = train(model, train_loader, optimizer, loss_fn, device)
    valid_loss = evaluate(model, valid_loader, loss_fn, device)
```

### Inference

```python
# Load trained model
model = build_unet()
model.load_state_dict(torch.load('checkpoint.pth'))
model.eval()

# Predict
with torch.no_grad():
    prediction = model(input_image)
    prediction = torch.sigmoid(prediction)
```

## Model Architecture

### U-Net Architecture Details

**Encoder (Downsampling Path):**
- Input: 512×512×3 (RGB image)
- 4 encoder blocks with progressive feature extraction
- Channels: 64 → 128 → 256 → 512
- Max pooling for dimensionality reduction

**Bottleneck:**
- Deepest layer with 1024 channels
- Captures high-level semantic information

**Decoder (Upsampling Path):**
- 4 decoder blocks with progressive feature reconstruction
- Transposed convolutions for upsampling
- Skip connections concatenate encoder features
- Channels: 1024 → 512 → 256 → 128 → 64

**Output:**
- Single channel output (binary segmentation)
- Sigmoid activation for probability mapping

### Key Components

**Convolutional Block:**
- 2 × Conv2d (kernel=3, padding=1)
- Batch Normalization after each convolution
- ReLU activation functions

**Encoder Block:**
- Convolutional block + Max pooling (2×2)
- Returns both feature maps and pooled output

**Decoder Block:**
- Transposed convolution for upsampling
- Concatenation with skip connections
- Convolutional block for feature refinement

## Training

### Hyperparameters
| Parameter | Value |
|-----------|-------|
| Input Size | 512×512 |
| Batch Size | 2 |
| Learning Rate | 1e-4 |
| Optimizer | Adam |
| Loss Function | Dice-BCE Loss |
| Epochs | 50 |
| Learning Rate Scheduler | ReduceLROnPlateau |

### Data Augmentation
The following augmentation techniques are applied to training data:
- **Horizontal Flip**: p=1.0
- **Vertical Flip**: p=1.0
- **Rotation**: limit=45°, p=1.0
- **Resizing**: All images resized to 512×512

### Loss Functions

**Dice Loss:**
```
Dice = (2 * |X ∩ Y| + smooth) / (|X| + |Y| + smooth)
Loss = 1 - Dice
```

**Dice-BCE Loss (Combined):**
```
Loss = BCE Loss + Dice Loss
```

This combination helps handle class imbalance in medical image segmentation.

## Evaluation

### Evaluation Metrics

The model is evaluated using the following metrics:

| Metric | Description |
|--------|-------------|
| **Jaccard Index** | Intersection over Union (IoU) |
| **F1 Score** | Harmonic mean of precision and recall |
| **Recall** | True Positive Rate |
| **Precision** | Positive Predictive Value |
| **Accuracy** | Overall correctness |

All metrics are computed on binary predictions (threshold = 0.5).

### Evaluation Process
1. Load trained model checkpoint
2. Iterate through test dataset
3. Generate predictions with sigmoid activation
4. Apply threshold (0.5) for binary classification
5. Compute metrics for each sample
6. Average results across all test samples
7. Save visualization results

## Results

### Expected Performance
The model achieves competitive results on the DRIVE dataset:
- **Jaccard Index**: ~0.65-0.75
- **F1 Score**: ~0.78-0.85
- **Recall**: ~0.75-0.85
- **Precision**: ~0.75-0.82
- **Accuracy**: ~0.92-0.95

*Note: Exact values depend on training conditions and data preprocessing.*

### Output Format
Results are saved as composite images showing:
- **Left**: Original retinal image
- **Middle**: Ground truth vessel segmentation
- **Right**: Model prediction
- Key Features


## Dependencies

```
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.19.0
opencv-python>=4.5.0
albumentations>=1.0.0
scikit-learn>=0.24.0
matplotlib>=3.3.0
imageio>=2.9.0
tqdm>=4.50.0
```

### Installation Command
```bash
pip install torch torchvision numpy opencv-python albumentations scikit-learn matplotlib imageio tqdm
```

## File Organization

### Directories Created During Execution
```
new_data/
├── train/
│   ├── image/    # Augmented training images
│   └── mask/     # Augmented training masks
└── test/
    ├── image/    # Test images
    └── mask/     # Test masks

files/
└── checkpoint.pth    # Best trained model

results/
└── *.png            # Prediction results
```


## References

### Papers
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
  - Ronneberger, O., Fischer, P., & Brox, T. (2015)

### Datasets
- [DRIVE: Digital Retinal Images for Vessel Extraction](https://www.kaggle.com/datasets/cdeotte/retinal-vessel-blood-vessel-segmentation)

### Related Resources
- [Medical Image Segmentation with PyTorch](https://pytorch.org/tutorials/)
- [Albumentations Documentation](https://albumentations.ai/)
- [Scikit-learn Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
