# Retinoblastoma Detection System

AI-powered early detection system for retinoblastoma using YOLOv8 object detection with medical-specific preprocessing and augmentation.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
  - [Data Preprocessing](#data-preprocessing)
  - [Data Augmentation](#data-augmentation)
  - [Grad-CAM Annotation Generation](#grad-cam-annotation-generation)
  - [Model Training](#model-training)
  - [Model Evaluation](#model-evaluation)
  - [Inference](#inference)
- [Jupyter Notebooks](#jupyter-notebooks)
- [Advanced Configuration](#advanced-configuration)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)

## Overview

This codebase implements a complete pipeline for retinoblastoma detection from fundus images:

1. **Data Preprocessing**: CLAHE enhancement, vessel enhancement, normalization
2. **Data Augmentation**: Medical-specific augmentations optimized for retinal images
3. **Weakly Supervised Learning**: Grad-CAM based pseudo bounding box generation
4. **Object Detection**: YOLOv8 training for tumor localization
5. **Evaluation**: Comprehensive metrics and visualization

## Features

- ✅ Medical-specific image preprocessing (CLAHE, vessel enhancement)
- ✅ Advanced data augmentation pipeline with Albumentations
- ✅ Grad-CAM based pseudo bounding box generation (weakly supervised learning)
- ✅ YOLOv8 training with automatic dataset preparation
- ✅ Comprehensive evaluation metrics and visualization
- ✅ Model export for deployment (ONNX, TorchScript, TFLite)
- ✅ Interactive Jupyter notebooks for exploration and analysis
- ✅ Package management with `uv` (fast Python package installer)

## Project Structure

```
codebase/
├── src/
│   ├── preprocessing.py       # Image preprocessing (CLAHE, vessel enhancement)
│   ├── augmentation.py        # Data augmentation pipeline
│   ├── gradcam.py            # Pseudo bbox generation using Grad-CAM
│   ├── train_yolov8.py       # YOLOv8 training and evaluation
│   └── utils.py              # Visualization and helper functions
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_gradcam_annotation.ipynb
│   └── 03_training_visualization.ipynb
├── pyproject.toml            # uv package configuration
└── README.md                 # This file
```

## Installation

### Prerequisites

- Python 3.9 or higher
- CUDA-capable GPU (recommended for training)
- [uv](https://github.com/astral-sh/uv) package manager

### Step 1: Install uv

```bash
# On Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# On macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Step 2: Clone and Install Dependencies

```bash
cd codebase

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install all dependencies
uv pip install -e .
```

### Step 3: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "from ultralytics import YOLO; print('YOLOv8 installed successfully')"
```

## Quick Start

### 1. Prepare Your Dataset

Organize your dataset in the following structure:

```
your_dataset/
├── images/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── labels/  (YOLO format annotations)
    ├── image1.txt
    ├── image2.txt
    └── ...
```

Each label file should contain bounding boxes in YOLO format:
```
class_id x_center y_center width height
```

### 2. Preprocess Images

```bash
cd src
python preprocessing.py --input ../your_dataset/images --output ../preprocessed_data --size 640
```

### 3. Train YOLOv8 Model

```bash
python train_yolov8.py \
    --data ../dataset \
    --images-dir ../preprocessed_data \
    --labels-dir ../your_dataset/labels \
    --model-size m \
    --epochs 100 \
    --batch-size 16
```

### 4. Evaluate and Visualize

See the results in `runs/train_*/retinoblastoma_detector/` and use the `03_training_visualization.ipynb` notebook.

## Usage

### Data Preprocessing

#### Command Line

```bash
# Single image
python src/preprocessing.py --input image.jpg --output processed.jpg --size 640

# Batch processing
python src/preprocessing.py --input images/ --output preprocessed/ --size 640

# Custom options
python src/preprocessing.py \
    --input images/ \
    --output preprocessed/ \
    --size 640 \
    --no-clahe \
    --no-vessel
```

#### Python API

```python
from preprocessing import preprocess_retinal_image, batch_preprocess

# Single image
processed = preprocess_retinal_image(
    'image.jpg',
    output_path='processed.jpg',
    target_size=(640, 640),
    apply_clahe=True,
    apply_vessel_enhancement=True
)

# Batch processing
batch_preprocess('images/', 'preprocessed/', target_size=(640, 640))
```

### Data Augmentation

#### Command Line

```bash
python src/augmentation.py \
    --image-dir images/ \
    --output-dir augmented/ \
    --num-aug 5 \
    --level advanced \
    --size 640
```

#### Python API

```python
from augmentation import RetinalAugmentor, augment_dataset

# Initialize augmentor
augmentor = RetinalAugmentor(image_size=640, augmentation_level='medium')

# Augment single image
result = augmentor.augment_image(
    image=img,
    bboxes=[[0.5, 0.5, 0.2, 0.2]],
    class_labels=[0],
    is_train=True
)

# Augment entire dataset
augment_dataset(
    'images/',
    'labels.txt',
    'augmented/',
    num_augmentations=5,
    augmentation_level='advanced'
)
```

### Grad-CAM Annotation Generation

For datasets with only classification labels (no bounding boxes):

#### Command Line

```bash
python src/gradcam.py \
    --image-dir rb_positive_images/ \
    --output-dir pseudo_annotations/ \
    --threshold 0.5 \
    --model-name resnet50
```

#### Python API

```python
from gradcam import generate_pseudo_boxes, PseudoBBoxGenerator

# Simple usage
generate_pseudo_boxes(
    'rb_positive_images/',
    'pseudo_annotations/',
    threshold=0.5
)

# Advanced usage with custom model
generator = PseudoBBoxGenerator(model_name='resnet50')
generator.process_dataset(
    'rb_positive_images/',
    'pseudo_annotations/',
    threshold=0.5,
    save_visualizations=True
)
```

### Model Training

#### Command Line

```bash
# Basic training
python src/train_yolov8.py \
    --data dataset/data.yaml \
    --model-size m \
    --epochs 100 \
    --batch-size 16

# Advanced training
python src/train_yolov8.py \
    --data dataset \
    --images-dir preprocessed_images/ \
    --labels-dir labels/ \
    --model-size l \
    --epochs 200 \
    --batch-size 32 \
    --lr0 0.001 \
    --patience 100 \
    --device cuda
```

#### Python API

```python
from train_yolov8 import train_model, RetinoblastomaDetector

# Option 1: With prepared data.yaml
detector = train_model('dataset/data.yaml', epochs=100)

# Option 2: Prepare dataset during training
detector = train_model(
    data_path='dataset_output',
    images_dir='preprocessed_images/',
    labels_dir='labels/',
    model_size='m',
    epochs=100,
    batch_size=16,
    class_names=['retinoblastoma']
)
```

### Model Evaluation

```python
from train_yolov8 import RetinoblastomaDetector

# Load trained model
detector = RetinoblastomaDetector(model_size='m')
detector.load_model('runs/train_*/retinoblastoma_detector/weights/best.pt')

# Evaluate on test set
results = detector.evaluate('dataset/data.yaml', split='test')

print(f"mAP@0.5: {results.box.map50:.4f}")
print(f"Precision: {results.box.mp:.4f}")
print(f"Recall: {results.box.mr:.4f}")
```

### Inference

```python
from train_yolov8 import RetinoblastomaDetector

# Load model
detector = RetinoblastomaDetector(model_size='m')
detector.load_model('path/to/best.pt')

# Single image
results = detector.predict(
    'test_image.jpg',
    conf_threshold=0.25,
    save=True,
    save_dir='predictions/'
)

# Batch prediction
results = detector.predict(
    'test_images/',
    conf_threshold=0.25,
    save=True
)

# Access predictions
for result in results:
    boxes = result.boxes.xyxy  # Bounding boxes
    confidences = result.boxes.conf  # Confidence scores
    classes = result.boxes.cls  # Class IDs
```

## Jupyter Notebooks

### 01_data_exploration.ipynb

- Dataset statistics and distributions
- Image quality analysis
- Annotation visualization
- Preprocessing comparison

**Usage:**
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

### 02_gradcam_annotation.ipynb

- Grad-CAM based pseudo bounding box generation
- Threshold tuning
- Visualization of attention maps
- Batch annotation generation

**Usage:**
```bash
jupyter notebook notebooks/02_gradcam_annotation.ipynb
```

### 03_training_visualization.ipynb

- Training curves analysis
- Model performance metrics
- Error analysis
- Prediction visualization
- Model export

**Usage:**
```bash
jupyter notebook notebooks/03_training_visualization.ipynb
```

## Advanced Configuration

### YOLOv8 Model Sizes

| Model | Size | Speed | mAP | Use Case |
|-------|------|-------|-----|----------|
| YOLOv8n | Nano | Fastest | Lowest | Edge devices, real-time |
| YOLOv8s | Small | Fast | Medium | Mobile deployment |
| YOLOv8m | Medium | Balanced | Good | Recommended for most cases |
| YOLOv8l | Large | Slow | High | High accuracy requirements |
| YOLOv8x | XLarge | Slowest | Highest | Maximum accuracy |

### Augmentation Levels

- **Light**: Basic geometric transforms (flip, rotate ±15°)
- **Medium**: Geometric + photometric (brightness, contrast, noise) - **Recommended**
- **Advanced**: All augmentations including CLAHE, color jitter, coarse dropout

### Training Hyperparameters

```python
detector.train(
    data_yaml='data.yaml',
    epochs=100,           # Number of training epochs
    imgsz=640,           # Input image size
    batch_size=16,       # Batch size (adjust based on GPU memory)
    lr0=0.01,           # Initial learning rate
    patience=50,         # Early stopping patience
    optimizer='AdamW',   # Optimizer
    cos_lr=True,        # Cosine learning rate schedule
    amp=True            # Automatic Mixed Precision
)
```

## Troubleshooting

### CUDA Out of Memory

```python
# Reduce batch size
detector.train(..., batch_size=8)

# Use smaller model
detector = RetinoblastomaDetector(model_size='s')
```

### Low mAP Performance

1. **Increase training data**: Aim for 500+ annotated images
2. **Use data augmentation**: Set `augmentation_level='advanced'`
3. **Train longer**: Increase epochs and patience
4. **Use larger model**: Try YOLOv8l or YOLOv8x
5. **Adjust learning rate**: Try lr0=0.001 or lr0=0.005

### Grad-CAM Not Detecting Tumors

1. **Train classification model first**: Pretrained models may not work well
2. **Adjust threshold**: Try values between 0.3 and 0.7
3. **Use different backbone**: Try 'resnet101' or 'efficientnet_b0'
4. **Check input images**: Ensure they are positive cases

### Package Installation Issues

```bash
# Clear cache and reinstall
uv cache clean
uv pip install --reinstall -e .

# Install with specific CUDA version
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Model Export for Deployment

### ONNX (Recommended)

```python
detector.export_model(format='onnx', save_dir='deployed_models/')
```

### TensorFlow Lite (Mobile)

```python
detector.export_model(format='tflite', save_dir='deployed_models/')
```

### CoreML (iOS)

```python
detector.export_model(format='coreml', save_dir='deployed_models/')
```

## Performance Benchmarks

Expected performance on retinoblastoma detection (with proper dataset):

| Metric | Target | Excellent |
|--------|--------|-----------|
| mAP@0.5 | > 0.75 | > 0.85 |
| Precision | > 0.80 | > 0.90 |
| Recall | > 0.85 | > 0.95 |
| Inference (GPU) | < 20ms | < 10ms |

## Citation

If you use this codebase in your research, please cite:

```bibtex
@misc{retinoblastoma-detection,
  title={AI-Powered Early Detection System for Retinoblastoma},
  author={Your Name},
  year={2024},
  howpublished={\url{https://github.com/yourusername/retinoblastoma-detection}}
}
```

## License

This project is licensed under the MIT License.

## Acknowledgments

- YOLOv8 by Ultralytics
- Albumentations library for augmentation
- PyTorch and torchvision teams

## Support

For issues and questions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review Jupyter notebooks for examples
3. Open an issue on GitHub

---

**Happy Training! 🚀**
