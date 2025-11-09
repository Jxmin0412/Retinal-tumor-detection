"""
Retinoblastoma Detection System
AI-powered early detection using YOLOv8 and medical-specific preprocessing.
"""

__version__ = "0.1.0"

from .preprocessing import (
    RetinalPreprocessor,
    preprocess_retinal_image,
    batch_preprocess
)

from .augmentation import (
    RetinalAugmentor,
    get_augmentation_pipeline,
    augment_dataset
)

from .gradcam import (
    GradCAM,
    PseudoBBoxGenerator,
    generate_pseudo_boxes
)

from .train_yolov8 import (
    RetinoblastomaDetector,
    train_model
)

from .utils import (
    Visualizer,
    MetricsCalculator,
    yolo_to_xyxy,
    xyxy_to_yolo,
    load_yolo_annotations,
    save_yolo_annotations
)

__all__ = [
    # Preprocessing
    'RetinalPreprocessor',
    'preprocess_retinal_image',
    'batch_preprocess',

    # Augmentation
    'RetinalAugmentor',
    'get_augmentation_pipeline',
    'augment_dataset',

    # Grad-CAM
    'GradCAM',
    'PseudoBBoxGenerator',
    'generate_pseudo_boxes',

    # Training
    'RetinoblastomaDetector',
    'train_model',

    # Utils
    'Visualizer',
    'MetricsCalculator',
    'yolo_to_xyxy',
    'xyxy_to_yolo',
    'load_yolo_annotations',
    'save_yolo_annotations',
]
