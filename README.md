## Skin Lesion Classification

## Overview

This project implements a deep learning solution for classifying skin lesions into seven different categories using convolutional neural networks. The assignment focuses on image classification of dermatological images from the ISIC 2018 Challenge dataset, with the goal of achieving high accuracy and balanced performance across all classes.

## Dataset

The project uses a subset of the ISIC 2018 Challenge dataset containing approximately 3,800 images of skin lesions. The dataset includes seven classes:

1. **MEL** - Melanoma
2. **NV** - Melanocytic nevus  
3. **BCC** - Basal cell carcinoma
4. **AKIEC** - Actinic keratosis
5. **BKL** - Benign keratosis
6. **DF** - Dermatofibroma
7. **VASC** - Vascular lesion

### Data Structure
- **Training set**: `train.csv` with corresponding images
- **Validation set**: `val.csv` with corresponding images
- **Small datasets**: `train_small.csv` and `val_small.csv` (first 200 samples) for debugging
- **Images**: Named as `ISIC_XXXXXXX.jpg` in the `/content/data/img/` directory

## Project Structure

```
Skin-Lession-Detection/
├── main.ipynb              # Main Jupyter notebook with task implementations
├── train.py                # Training loop and model evaluation functions
├── models.py               # Neural network model definitions
├── datasets1.py            # Custom PyTorch dataset classes
├── explore.py              # Data exploration and visualization utilities
├── sc1.py                  # Additional utility functions
├── saved_models/           # Directory for saved model checkpoints
├── logs/                   # Training logs and outputs
└── wandb/                  # Weights & Biases experiment tracking
```

## Key Features

### 1. Data Exploration and Analysis
- **Class distribution analysis** to identify data imbalance issues
- **Data quality checks** including missing values and duplicate detection
- **Visualization tools** for understanding dataset characteristics

### 2. Model Architectures

#### Baseline CNN (`SimpleBNConv`)
- 5 convolutional layers with increasing channels (8, 16, 32, 64, 128)
- Batch normalization and ReLU activation
- Max pooling for downsampling
- Fully connected layer for classification

#### Transfer Learning Models
- **ResNet18**: Pre-trained on ImageNet with fine-tuning
- **MobileNet V3**: Both small and large variants
- **EfficientNet B0**: State-of-the-art efficient architecture

#### Custom Architectures
- **CustomModel**: Enhanced CNN with improved channel progression
- **FiveCrop Model**: Test-time augmentation for improved accuracy

### 3. Data Augmentation
- **Random horizontal flips** (appropriate for skin lesions)
- **Color jittering** for robustness to lighting variations
- **Random cropping** for spatial augmentation
- **Five-crop augmentation** (challenge task) for test-time augmentation

### 4. Training Features
- **Weighted sampling** to handle class imbalance
- **Class-weighted loss functions** for balanced learning
- **Comprehensive metrics**: Accuracy, UAR (Unweighted Average Recall)
- **Confusion matrix visualization** for detailed performance analysis
- **Weights & Biases integration** for experiment tracking

## Performance Results

### Best Performance Achieved
- **Model**: EfficientNet B0
- **Accuracy**: 77%
- **UAR (Unweighted Average Recall)**: 72%

### Key Improvements Implemented
1. **Class Imbalance Handling**: Weighted sampling and class-weighted loss
2. **Data Augmentation**: Random flips, color jittering, and cropping
3. **Transfer Learning**: Pre-trained models with fine-tuning
4. **Architecture Optimization**: Custom models with improved feature extraction

## Technical Implementation

### Dependencies
```python
torch>=1.9.0
torchvision>=0.10.0
torchmetrics>=0.11.3
wandb>=0.19.9
pandas
numpy
matplotlib
seaborn
PIL
```

### Training Configuration
- **Batch Size**: 64
- **Learning Rate**: 0.0001
- **Epochs**: 5 (configurable)
- **Optimizer**: Adam
- **Loss Function**: CrossEntropyLoss with class weights
- **Device**: CUDA (if available), CPU fallback

### Data Preprocessing
- **Image Resize**: 224x224 pixels
- **Normalization**: ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **Augmentation**: Applied only to training set

## Usage

### Running the Project

1. **Setup Environment**:
   ```bash
   pip install torch torchvision torchmetrics wandb pandas numpy matplotlib seaborn pillow
   ```

2. **Run Main Notebook**:
   ```bash
   jupyter notebook main.ipynb
   ```

3. **Training Models**:
   ```python
   # Example training configuration
   model = models.EfficientNet(num_classes=7)
   train.train_model(model, train_loader, val_loader, optimizer, criterion,
                     class_names, n_epochs, project_name, ident_str)
   ```

### Key Functions

#### Data Loading
```python
# Create datasets with augmentation
train_dataset = LesionDataset('/path/to/images', '/path/to/train.csv', augment=True)
val_dataset = LesionDataset('/path/to/images', '/path/to/val.csv', augment=False)
```

#### Model Training
```python
# Train with weighted sampling for class imbalance
train_loader = DataLoader(train_dataset, batch_size=64, sampler=weighted_sampler)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
```

## Experiment Tracking

The project uses Weights & Biases for comprehensive experiment tracking:
- **Metrics**: Training/validation loss, accuracy, UAR
- **Visualizations**: Confusion matrices, learning curves
- **Model Comparison**: Side-by-side performance analysis
- **Hyperparameter Tracking**: Learning rates, batch sizes, model architectures

## Key Findings

### Data Issues Identified
1. **Class Imbalance**: Significant imbalance between classes (NV dominant, VASC rare)
2. **No Missing Values**: Clean dataset with complete annotations
3. **No Duplicates**: Unique images across train/validation splits

### Solutions Implemented
1. **Weighted Sampling**: Balanced training through weighted random sampling
2. **Class-Weighted Loss**: Penalized misclassification of minority classes
3. **Data Augmentation**: Increased effective dataset size and robustness
4. **Transfer Learning**: Leveraged pre-trained features for better generalization

### Performance Analysis
- **Baseline CNN**: ~60-70% accuracy, ~20-40% UAR
- **With Class Balancing**: Improved UAR significantly
- **Transfer Learning**: Substantial improvement in both accuracy and UAR
- **EfficientNet**: Best overall performance with 77% accuracy and 72% UAR

## Challenges and Solutions

### Challenge 1: Class Imbalance
- **Problem**: Severe imbalance between classes
- **Solution**: Weighted sampling and class-weighted loss functions

### Challenge 2: Limited Data
- **Problem**: Small dataset for deep learning
- **Solution**: Data augmentation and transfer learning

### Challenge 3: Model Generalization
- **Problem**: Overfitting to training data
- **Solution**: Regularization, dropout, and proper validation

## Future Improvements

1. **Ensemble Methods**: Combine multiple models for better performance
2. **Advanced Augmentation**: Mixup, CutMix, or other advanced techniques
3. **Architecture Search**: Neural architecture search for optimal models
4. **Multi-scale Training**: Different input resolutions for robustness
5. **Attention Mechanisms**: Focus on relevant lesion features

## Academic Context

This project was developed as part of CSE3001 (Deep Learning) coursework.

## License

The dataset is from the ISIC 2018 Challenge and is used under appropriate academic licensing.

