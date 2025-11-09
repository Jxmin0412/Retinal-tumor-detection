"""
YOLOv8 Training Module for Retinoblastoma Detection
Complete training pipeline with data preparation, model training, and evaluation.
"""

from ultralytics import YOLO
import yaml
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import shutil
import os
from datetime import datetime
import json
import matplotlib.pyplot as plt
import seaborn as sns


class RetinoblastomaDetector:
    """
    YOLOv8-based retinoblastoma detection trainer and evaluator.
    """

    def __init__(
        self,
        model_size: str = 'n',
        pretrained: bool = True,
        device: str = 'cuda'
    ):
        """
        Initialize YOLOv8 detector.

        Args:
            model_size: YOLOv8 model size ('n', 's', 'm', 'l', 'x')
                n: nano (fastest, least accurate)
                s: small
                m: medium
                l: large
                x: extra large (slowest, most accurate)
            pretrained: Whether to use COCO pretrained weights
            device: Device to train on ('cuda' or 'cpu')
        """
        self.model_size = model_size
        self.device = device

        # Initialize model
        model_name = f'yolov8{model_size}.pt' if pretrained else f'yolov8{model_size}.yaml'
        self.model = YOLO(model_name)

        print(f"Initialized YOLOv8{model_size.upper()} model")
        print(f"Device: {device}")

    def prepare_dataset(
        self,
        images_dir: str,
        labels_dir: str,
        output_dir: str,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        class_names: Optional[List[str]] = None
    ) -> str:
        """
        Prepare dataset in YOLOv8 format with train/val/test splits.

        Args:
            images_dir: Directory containing all images
            labels_dir: Directory containing YOLO format label files
            output_dir: Output directory for organized dataset
            train_ratio: Ratio of training data
            val_ratio: Ratio of validation data
            test_ratio: Ratio of test data
            class_names: List of class names (default: ['retinoblastoma'])

        Returns:
            Path to generated data.yaml file
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

        if class_names is None:
            class_names = ['retinoblastoma']

        # Create dataset structure
        dataset_path = Path(output_dir)
        for split in ['train', 'val', 'test']:
            (dataset_path / split / 'images').mkdir(parents=True, exist_ok=True)
            (dataset_path / split / 'labels').mkdir(parents=True, exist_ok=True)

        # Get all image files
        images_path = Path(images_dir)
        labels_path = Path(labels_dir)

        image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
        print(f"Found {len(image_files)} images")

        # Shuffle and split
        import random
        random.seed(42)
        random.shuffle(image_files)

        num_train = int(len(image_files) * train_ratio)
        num_val = int(len(image_files) * val_ratio)

        train_files = image_files[:num_train]
        val_files = image_files[num_train:num_train + num_val]
        test_files = image_files[num_train + num_val:]

        print(f"Split: Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")

        # Copy files to respective directories
        for split_name, split_files in [('train', train_files), ('val', val_files), ('test', test_files)]:
            for img_file in split_files:
                # Copy image
                dst_img = dataset_path / split_name / 'images' / img_file.name
                shutil.copy2(img_file, dst_img)

                # Copy label if exists
                label_file = labels_path / f"{img_file.stem}.txt"
                if label_file.exists():
                    dst_label = dataset_path / split_name / 'labels' / f"{img_file.stem}.txt"
                    shutil.copy2(label_file, dst_label)

        # Create data.yaml
        data_yaml = {
            'path': str(dataset_path.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(class_names),
            'names': class_names
        }

        yaml_path = dataset_path / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml, f, default_flow_style=False)

        print(f"Dataset prepared at: {dataset_path}")
        print(f"data.yaml created at: {yaml_path}")

        return str(yaml_path)

    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        imgsz: int = 640,
        batch_size: int = 16,
        lr0: float = 0.01,
        patience: int = 50,
        save_dir: Optional[str] = None,
        resume: bool = False,
        **kwargs
    ) -> Dict:
        """
        Train YOLOv8 model on retinoblastoma dataset.

        Args:
            data_yaml: Path to data.yaml configuration file
            epochs: Number of training epochs
            imgsz: Input image size (square)
            batch_size: Batch size for training
            lr0: Initial learning rate
            patience: Early stopping patience (epochs without improvement)
            save_dir: Directory to save training results
            resume: Resume training from last checkpoint
            **kwargs: Additional training arguments for YOLO

        Returns:
            Training results dictionary

        Example:
            >>> detector = RetinoblastomaDetector('m')
            >>> results = detector.train('data.yaml', epochs=100, batch_size=16)
        """
        if save_dir is None:
            save_dir = f"runs/train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        print(f"\n{'='*50}")
        print(f"Starting YOLOv8{self.model_size.upper()} Training")
        print(f"{'='*50}")
        print(f"Epochs: {epochs}")
        print(f"Image size: {imgsz}")
        print(f"Batch size: {batch_size}")
        print(f"Learning rate: {lr0}")
        print(f"Device: {self.device}")
        print(f"Save directory: {save_dir}")
        print(f"{'='*50}\n")

        # Training arguments
        train_args = {
            'data': data_yaml,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch_size,
            'lr0': lr0,
            'patience': patience,
            'device': self.device,
            'project': save_dir,
            'name': 'retinoblastoma_detector',
            'exist_ok': True,
            'pretrained': True,
            'optimizer': 'AdamW',
            'verbose': True,
            'seed': 42,
            'deterministic': False,
            'single_cls': False,
            'rect': False,
            'cos_lr': True,
            'close_mosaic': 10,
            'resume': resume,
            'amp': True,  # Automatic Mixed Precision
            'fraction': 1.0,
            'profile': False,
            'freeze': None,
            'multi_scale': False,
            'overlap_mask': True,
            'mask_ratio': 4,
            'dropout': 0.0,
            'val': True,
            'split': 'val',
            'save_period': -1,
            'cache': False,
            'workers': 8,
            'plots': True,
            **kwargs
        }

        # Start training
        results = self.model.train(**train_args)

        print(f"\nTraining complete! Results saved to: {save_dir}")

        return results

    def evaluate(
        self,
        data_yaml: str,
        split: str = 'test',
        imgsz: int = 640,
        batch_size: int = 16,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45
    ) -> Dict:
        """
        Evaluate trained model on test/validation set.

        Args:
            data_yaml: Path to data.yaml
            split: Dataset split to evaluate ('val' or 'test')
            imgsz: Input image size
            batch_size: Batch size for evaluation
            conf_threshold: Confidence threshold for predictions
            iou_threshold: IoU threshold for NMS

        Returns:
            Evaluation metrics dictionary
        """
        print(f"\nEvaluating model on {split} set...")

        results = self.model.val(
            data=data_yaml,
            split=split,
            imgsz=imgsz,
            batch=batch_size,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            plots=True,
            save_json=True,
            save_hybrid=False,
            verbose=True
        )

        # Print metrics
        print(f"\n{'='*50}")
        print(f"Evaluation Results ({split} set)")
        print(f"{'='*50}")
        print(f"mAP@0.5: {results.box.map50:.4f}")
        print(f"mAP@0.5:0.95: {results.box.map:.4f}")
        print(f"Precision: {results.box.mp:.4f}")
        print(f"Recall: {results.box.mr:.4f}")
        print(f"{'='*50}\n")

        return results

    def predict(
        self,
        image_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        save: bool = True,
        save_dir: Optional[str] = None
    ):
        """
        Run inference on a single image or directory.

        Args:
            image_path: Path to image or directory
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            save: Whether to save annotated results
            save_dir: Directory to save results

        Returns:
            Prediction results
        """
        results = self.model.predict(
            source=image_path,
            conf=conf_threshold,
            iou=iou_threshold,
            save=save,
            save_dir=save_dir,
            device=self.device,
            verbose=True
        )

        return results

    def export_model(
        self,
        format: str = 'onnx',
        save_dir: Optional[str] = None,
        imgsz: int = 640
    ) -> str:
        """
        Export model to different formats for deployment.

        Args:
            format: Export format ('onnx', 'torchscript', 'coreml', 'tflite', etc.)
            save_dir: Directory to save exported model
            imgsz: Input image size

        Returns:
            Path to exported model
        """
        print(f"Exporting model to {format.upper()} format...")

        export_path = self.model.export(
            format=format,
            imgsz=imgsz,
            device=self.device
        )

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            dst_path = Path(save_dir) / Path(export_path).name
            shutil.move(export_path, dst_path)
            export_path = str(dst_path)

        print(f"Model exported to: {export_path}")
        return export_path

    def save_model(self, save_path: str) -> None:
        """Save trained model checkpoint."""
        self.model.save(save_path)
        print(f"Model saved to: {save_path}")

    def load_model(self, model_path: str) -> None:
        """Load trained model checkpoint."""
        self.model = YOLO(model_path)
        print(f"Model loaded from: {model_path}")


def train_model(
    data_path: str,
    images_dir: Optional[str] = None,
    labels_dir: Optional[str] = None,
    model_size: str = 'm',
    epochs: int = 100,
    batch_size: int = 16,
    imgsz: int = 640,
    lr0: float = 0.01,
    patience: int = 50,
    save_dir: Optional[str] = None,
    class_names: Optional[List[str]] = None
) -> RetinoblastomaDetector:
    """
    Convenience function to train YOLOv8 model.

    Args:
        data_path: Path to data.yaml OR directory containing dataset to prepare
        images_dir: (Optional) If data_path is not yaml, directory with images
        labels_dir: (Optional) If data_path is not yaml, directory with labels
        model_size: YOLOv8 size ('n', 's', 'm', 'l', 'x')
        epochs: Training epochs
        batch_size: Batch size
        imgsz: Image size
        lr0: Initial learning rate
        patience: Early stopping patience
        save_dir: Save directory
        class_names: List of class names

    Returns:
        Trained RetinoblastomaDetector instance

    Example:
        >>> # Option 1: With prepared data.yaml
        >>> detector = train_model('dataset/data.yaml', epochs=100)

        >>> # Option 2: Prepare dataset first
        >>> detector = train_model(
        ...     data_path='dataset',
        ...     images_dir='images/',
        ...     labels_dir='labels/',
        ...     epochs=100
        ... )
    """
    detector = RetinoblastomaDetector(model_size=model_size)

    # Check if we need to prepare dataset
    if not data_path.endswith('.yaml'):
        if images_dir is None or labels_dir is None:
            raise ValueError("images_dir and labels_dir required when data_path is not a yaml file")

        print("Preparing dataset...")
        data_yaml = detector.prepare_dataset(
            images_dir=images_dir,
            labels_dir=labels_dir,
            output_dir=data_path,
            class_names=class_names
        )
    else:
        data_yaml = data_path

    # Train model
    detector.train(
        data_yaml=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch_size=batch_size,
        lr0=lr0,
        patience=patience,
        save_dir=save_dir
    )

    return detector


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLOv8 for retinoblastoma detection")

    # Data arguments
    parser.add_argument('--data', type=str, required=True,
                        help='Path to data.yaml or dataset directory')
    parser.add_argument('--images-dir', type=str,
                        help='Images directory (if data is not yaml)')
    parser.add_argument('--labels-dir', type=str,
                        help='Labels directory (if data is not yaml)')

    # Model arguments
    parser.add_argument('--model-size', type=str, default='m',
                        choices=['n', 's', 'm', 'l', 'x'],
                        help='YOLOv8 model size')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size')
    parser.add_argument('--lr0', type=float, default=0.01,
                        help='Initial learning rate')
    parser.add_argument('--patience', type=int, default=50,
                        help='Early stopping patience')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to train on')
    parser.add_argument('--save-dir', type=str,
                        help='Directory to save results')

    # Evaluation arguments
    parser.add_argument('--eval-only', action='store_true',
                        help='Only run evaluation on trained model')
    parser.add_argument('--model-path', type=str,
                        help='Path to trained model for evaluation')

    args = parser.parse_args()

    if args.eval_only:
        if not args.model_path:
            raise ValueError("--model-path required for evaluation")

        detector = RetinoblastomaDetector(model_size=args.model_size, device=args.device)
        detector.load_model(args.model_path)
        detector.evaluate(args.data)
    else:
        train_model(
            data_path=args.data,
            images_dir=args.images_dir,
            labels_dir=args.labels_dir,
            model_size=args.model_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
            imgsz=args.imgsz,
            lr0=args.lr0,
            patience=args.patience,
            save_dir=args.save_dir
        )
