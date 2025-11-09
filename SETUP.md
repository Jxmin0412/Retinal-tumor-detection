# Setup Guide

## 📦 What's Included

Your retinoblastoma detection codebase includes:

### Core Modules (`src/`)
- ✅ **preprocessing.py** - CLAHE enhancement, vessel enhancement, normalization
- ✅ **augmentation.py** - Medical-specific data augmentation (3 intensity levels)
- ✅ **gradcam.py** - Weakly supervised bounding box generation
- ✅ **train_yolov8.py** - Complete YOLOv8 training pipeline
- ✅ **utils.py** - Visualization, metrics, helper functions

### Jupyter Notebooks (`notebooks/`)
- ✅ **01_data_exploration.ipynb** - Dataset analysis and statistics
- ✅ **02_gradcam_annotation.ipynb** - Pseudo bounding box generation
- ✅ **03_training_visualization.ipynb** - Training results and evaluation

### Configuration & Documentation
- ✅ **pyproject.toml** - uv package management configuration
- ✅ **README.md** - Comprehensive documentation
- ✅ **quick_start.py** - Interactive setup script
- ✅ **.gitignore** - Version control configuration

## 🚀 Installation (On Your Training Machine)

### Step 1: Install uv Package Manager

**On Windows:**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**On Linux/macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Step 2: Create Virtual Environment and Install Dependencies

```bash
cd codebase

# Create virtual environment
uv venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install all dependencies
uv pip install ultralytics opencv-python albumentations torch torchvision numpy matplotlib pillow scikit-learn pandas tqdm pyyaml tensorboard jupyter ipykernel seaborn
```

### Step 3: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "from ultralytics import YOLO; print('YOLOv8: OK')"
python -c "import albumentations; print('Albumentations: OK')"
```

Expected output:
```
PyTorch: 2.x.x, CUDA: True
YOLOv8: OK
Albumentations: OK
```

## 📁 Prepare Your Dataset

Organize your dataset in this structure:

```
your_dataset/
├── images/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
└── labels/  (YOLO format)
    ├── img_001.txt
    ├── img_002.txt
    └── ...
```

**Label format** (YOLO): Each `.txt` file contains one line per bounding box:
```
class_id x_center y_center width height
```
where all coordinates are normalized to [0, 1].

Example:
```
0 0.5 0.5 0.2 0.3
```

## 🎯 Quick Start Options

### Option 1: Interactive Script (Recommended for First-Time Users)

```bash
python quick_start.py
```

This will guide you through:
1. Data preprocessing
2. Data augmentation (optional)
3. Model training

### Option 2: Step-by-Step Manual Execution

#### 1. Preprocess Images
```bash
cd src
python preprocessing.py --input ../your_dataset/images --output ../preprocessed_data --size 640
```

#### 2. Train Model
```bash
python train_yolov8.py \
    --data ../dataset_prepared \
    --images-dir ../preprocessed_data \
    --labels-dir ../your_dataset/labels \
    --model-size m \
    --epochs 100 \
    --batch-size 16
```

#### 3. Evaluate Results
Open `notebooks/03_training_visualization.ipynb` in Jupyter:
```bash
jupyter notebook notebooks/03_training_visualization.ipynb
```

### Option 3: Python API (For Integration)

```python
from src.preprocessing import batch_preprocess
from src.train_yolov8 import train_model

# Preprocess
batch_preprocess('raw_images/', 'preprocessed/', target_size=(640, 640))

# Train
detector = train_model(
    data_path='dataset',
    images_dir='preprocessed/',
    labels_dir='labels/',
    model_size='m',
    epochs=100,
    batch_size=16
)
```

## 🔧 Model Size Selection

Choose based on your requirements:

| Model | Parameters | Speed | Accuracy | Use Case |
|-------|-----------|-------|----------|----------|
| YOLOv8n | 3.2M | ⚡⚡⚡⚡⚡ | ⭐⭐⭐ | Edge devices, real-time |
| YOLOv8s | 11.2M | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Mobile deployment |
| **YOLOv8m** | 25.9M | ⚡⚡⚡ | ⭐⭐⭐⭐⭐ | **Recommended** |
| YOLOv8l | 43.7M | ⚡⚡ | ⭐⭐⭐⭐⭐⭐ | High accuracy |
| YOLOv8x | 68.2M | ⚡ | ⭐⭐⭐⭐⭐⭐⭐ | Maximum accuracy |

**Recommendation:** Start with **YOLOv8m** for a good balance of speed and accuracy.

## 💾 GPU Memory Requirements

| Batch Size | Model | GPU Memory |
|------------|-------|------------|
| 16 | YOLOv8n | ~4GB |
| 16 | YOLOv8s | ~6GB |
| 16 | YOLOv8m | ~8GB |
| 16 | YOLOv8l | ~10GB |
| 8 | YOLOv8x | ~12GB |

**If you get CUDA Out of Memory error:**
- Reduce batch size: `--batch-size 8` or `--batch-size 4`
- Use smaller model: `--model-size s`

## 📊 Expected Training Time

On NVIDIA RTX 3090 (24GB):

| Dataset Size | Model | Epochs | Time |
|--------------|-------|--------|------|
| 500 images | YOLOv8m | 100 | ~30 min |
| 1000 images | YOLOv8m | 100 | ~1 hour |
| 2000 images | YOLOv8m | 100 | ~2 hours |

## ⚠️ Common Issues & Solutions

### 1. "CUDA not available"
**Solution:**
- Install CUDA-enabled PyTorch:
  ```bash
  uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
  ```

### 2. "No module named 'ultralytics'"
**Solution:**
```bash
uv pip install ultralytics
```

### 3. "Permission denied" when installing uv
**Solution (Windows):**
Run PowerShell as Administrator

**Solution (Linux/macOS):**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.cargo/bin:$PATH"
```

### 4. Low mAP (<0.6)
**Solutions:**
- Increase dataset size (aim for 500+ images)
- Use data augmentation
- Train longer (200+ epochs)
- Use larger model (YOLOv8l or YOLOv8x)

### 5. "File not found" errors in notebooks
**Solution:**
Update file paths in notebook cells to match your directory structure.

## 📚 Next Steps After Setup

1. **Explore your data:** Run `01_data_exploration.ipynb`
2. **If you need annotations:** Use `02_gradcam_annotation.ipynb`
3. **Train your model:** Use `quick_start.py` or manual commands
4. **Analyze results:** Run `03_training_visualization.ipynb`
5. **Deploy:** Export model using instructions in README.md

## 🆘 Getting Help

1. Check **README.md** for detailed documentation
2. Review Jupyter notebooks for examples
3. Check **Troubleshooting** section in README.md
4. Verify your dataset format matches YOLO specification

## 🎓 Learning Resources

- **YOLOv8 Documentation:** https://docs.ultralytics.com/
- **Albumentations Tutorial:** https://albumentations.ai/docs/
- **PyTorch Tutorial:** https://pytorch.org/tutorials/

---

**Ready to start? Run:** `python quick_start.py`

Good luck with your retinoblastoma detection project! 🚀
