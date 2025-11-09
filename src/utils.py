"""
Utility Functions for Retinoblastoma Detection
Visualization, metrics calculation, and helper functions.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
import json
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


class Visualizer:
    """Visualization utilities for retinoblastoma detection."""

    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Initialize visualizer.

        Args:
            class_names: List of class names for labeling
        """
        self.class_names = class_names or ['retinoblastoma']
        self.colors = self._generate_colors(len(self.class_names))

    def _generate_colors(self, num_classes: int) -> List[Tuple[int, int, int]]:
        """Generate distinct colors for each class."""
        np.random.seed(42)
        colors = []
        for _ in range(num_classes):
            colors.append(tuple(np.random.randint(0, 255, 3).tolist()))
        return colors

    def draw_boxes(
        self,
        image: Union[np.ndarray, str],
        boxes: List[List[float]],
        labels: List[int],
        scores: Optional[List[float]] = None,
        box_format: str = 'yolo',
        thickness: int = 2,
        show_label: bool = True,
        show_conf: bool = True
    ) -> np.ndarray:
        """
        Draw bounding boxes on image.

        Args:
            image: Input image (numpy array or path)
            boxes: List of bounding boxes
            labels: List of class labels
            scores: List of confidence scores (optional)
            box_format: Format of boxes ('yolo' or 'xyxy')
            thickness: Line thickness
            show_label: Whether to show class labels
            show_conf: Whether to show confidence scores

        Returns:
            Image with drawn bounding boxes

        Example:
            >>> viz = Visualizer()
            >>> result = viz.draw_boxes(img, [[0.5, 0.5, 0.2, 0.2]], [0], [0.95])
        """
        # Load image if path provided
        if isinstance(image, str):
            img = cv2.imread(image)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = image.copy()

        h, w = img.shape[:2]

        for idx, (box, label) in enumerate(zip(boxes, labels)):
            # Convert YOLO format to xyxy if needed
            if box_format == 'yolo':
                x_center, y_center, width, height = box
                x1 = int((x_center - width / 2) * w)
                y1 = int((y_center - height / 2) * h)
                x2 = int((x_center + width / 2) * w)
                y2 = int((y_center + height / 2) * h)
            else:  # xyxy format
                x1, y1, x2, y2 = map(int, box)

            # Draw rectangle
            color = self.colors[label % len(self.colors)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

            # Prepare label text
            if show_label or show_conf:
                text_parts = []
                if show_label:
                    text_parts.append(self.class_names[label])
                if show_conf and scores is not None:
                    text_parts.append(f"{scores[idx]:.2f}")
                text = " ".join(text_parts)

                # Draw label background
                (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)

                # Draw text
                cv2.putText(img, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return img

    def plot_training_curves(
        self,
        results_csv: str,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> None:
        """
        Plot training curves from YOLOv8 results.csv.

        Args:
            results_csv: Path to results.csv from training
            save_path: Path to save plot
            show: Whether to display plot
        """
        # Load results
        df = pd.read_csv(results_csv)
        df.columns = df.columns.str.strip()  # Remove whitespace

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Metrics', fontsize=16, fontweight='bold')

        # Plot 1: Loss curves
        ax = axes[0, 0]
        if 'train/box_loss' in df.columns:
            ax.plot(df['epoch'], df['train/box_loss'], label='Train Box Loss', marker='o')
        if 'val/box_loss' in df.columns:
            ax.plot(df['epoch'], df['val/box_loss'], label='Val Box Loss', marker='s')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Box Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 2: mAP curves
        ax = axes[0, 1]
        if 'metrics/mAP50(B)' in df.columns:
            ax.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5', marker='o', color='green')
        if 'metrics/mAP50-95(B)' in df.columns:
            ax.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', marker='s', color='blue')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('mAP')
        ax.set_title('Mean Average Precision')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 3: Precision and Recall
        ax = axes[1, 0]
        if 'metrics/precision(B)' in df.columns:
            ax.plot(df['epoch'], df['metrics/precision(B)'], label='Precision', marker='o', color='purple')
        if 'metrics/recall(B)' in df.columns:
            ax.plot(df['epoch'], df['metrics/recall(B)'], label='Recall', marker='s', color='orange')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.set_title('Precision & Recall')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 4: Learning Rate
        ax = axes[1, 1]
        if 'lr/pg0' in df.columns:
            ax.plot(df['epoch'], df['lr/pg0'], label='Learning Rate', marker='o', color='red')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training curves saved to: {save_path}")

        if show:
            plt.show()

    def plot_confusion_matrix(
        self,
        confusion_matrix: np.ndarray,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> None:
        """
        Plot confusion matrix.

        Args:
            confusion_matrix: Confusion matrix array
            save_path: Path to save plot
            show: Whether to display plot
        """
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names + ['background'],
            yticklabels=self.class_names + ['background']
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        if show:
            plt.show()

    def create_comparison_grid(
        self,
        images: List[np.ndarray],
        titles: Optional[List[str]] = None,
        rows: int = 2,
        cols: int = 3,
        figsize: Tuple[int, int] = (15, 10),
        save_path: Optional[str] = None
    ) -> None:
        """
        Create a grid of images for comparison.

        Args:
            images: List of images
            titles: List of titles for each image
            rows: Number of rows in grid
            cols: Number of columns in grid
            figsize: Figure size
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

        for idx, (ax, img) in enumerate(zip(axes, images)):
            ax.imshow(img)
            ax.axis('off')
            if titles and idx < len(titles):
                ax.set_title(titles[idx], fontsize=12, fontweight='bold')

        # Hide unused subplots
        for idx in range(len(images), len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()


class MetricsCalculator:
    """Calculate various detection metrics."""

    @staticmethod
    def calculate_iou(box1: List[float], box2: List[float], format: str = 'yolo') -> float:
        """
        Calculate IoU (Intersection over Union) between two boxes.

        Args:
            box1: First bounding box
            box2: Second bounding box
            format: Box format ('yolo' or 'xyxy')

        Returns:
            IoU score (0.0 to 1.0)
        """
        if format == 'yolo':
            # Convert to xyxy
            def yolo_to_xyxy(box, w=1, h=1):
                x_center, y_center, width, height = box
                x1 = (x_center - width / 2) * w
                y1 = (y_center - height / 2) * h
                x2 = (x_center + width / 2) * w
                y2 = (y_center + height / 2) * h
                return [x1, y1, x2, y2]

            box1 = yolo_to_xyxy(box1)
            box2 = yolo_to_xyxy(box2)

        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2

        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        intersection = max(0, x2_i - x1_i) * max(0, y2_i - y1_i)

        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    @staticmethod
    def calculate_map(
        predictions: List[Dict],
        ground_truths: List[Dict],
        iou_threshold: float = 0.5
    ) -> float:
        """
        Calculate mean Average Precision (mAP).

        Args:
            predictions: List of prediction dicts with 'boxes', 'labels', 'scores'
            ground_truths: List of ground truth dicts with 'boxes', 'labels'
            iou_threshold: IoU threshold for positive detection

        Returns:
            mAP score
        """
        # Simplified mAP calculation
        # For production, use official COCO evaluation toolkit
        all_precisions = []

        for pred, gt in zip(predictions, ground_truths):
            if len(gt['boxes']) == 0:
                continue

            # Sort predictions by confidence
            sorted_indices = np.argsort(pred['scores'])[::-1]
            pred_boxes = [pred['boxes'][i] for i in sorted_indices]

            true_positives = 0
            false_positives = 0

            for pred_box in pred_boxes:
                max_iou = 0
                for gt_box in gt['boxes']:
                    iou = MetricsCalculator.calculate_iou(pred_box, gt_box)
                    max_iou = max(max_iou, iou)

                if max_iou >= iou_threshold:
                    true_positives += 1
                else:
                    false_positives += 1

            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
            all_precisions.append(precision)

        return np.mean(all_precisions) if all_precisions else 0.0


def yolo_to_xyxy(box: List[float], img_width: int, img_height: int) -> List[int]:
    """
    Convert YOLO format box to xyxy format.

    Args:
        box: YOLO format [x_center, y_center, width, height] (normalized)
        img_width: Image width
        img_height: Image height

    Returns:
        Box in [x1, y1, x2, y2] format (pixel coordinates)
    """
    x_center, y_center, width, height = box
    x1 = int((x_center - width / 2) * img_width)
    y1 = int((y_center - height / 2) * img_height)
    x2 = int((x_center + width / 2) * img_width)
    y2 = int((y_center + height / 2) * img_height)
    return [x1, y1, x2, y2]


def xyxy_to_yolo(box: List[int], img_width: int, img_height: int) -> List[float]:
    """
    Convert xyxy format box to YOLO format.

    Args:
        box: Box in [x1, y1, x2, y2] format (pixel coordinates)
        img_width: Image width
        img_height: Image height

    Returns:
        YOLO format [x_center, y_center, width, height] (normalized)
    """
    x1, y1, x2, y2 = box
    x_center = ((x1 + x2) / 2) / img_width
    y_center = ((y1 + y2) / 2) / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    return [x_center, y_center, width, height]


def load_yolo_annotations(label_path: str) -> Tuple[List[int], List[List[float]]]:
    """
    Load YOLO format annotations from text file.

    Args:
        label_path: Path to YOLO annotation file

    Returns:
        Tuple of (class_ids, boxes) where boxes are in YOLO format
    """
    class_ids = []
    boxes = []

    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_ids.append(int(parts[0]))
                boxes.append([float(x) for x in parts[1:5]])

    return class_ids, boxes


def save_yolo_annotations(
    save_path: str,
    class_ids: List[int],
    boxes: List[List[float]]
) -> None:
    """
    Save annotations in YOLO format.

    Args:
        save_path: Path to save annotation file
        class_ids: List of class IDs
        boxes: List of boxes in YOLO format
    """
    with open(save_path, 'w') as f:
        for class_id, box in zip(class_ids, boxes):
            f.write(f"{class_id} {box[0]} {box[1]} {box[2]} {box[3]}\n")


def create_dataset_summary(dataset_dir: str, output_file: str = 'dataset_summary.json') -> Dict:
    """
    Create a summary of dataset statistics.

    Args:
        dataset_dir: Root directory of dataset
        output_file: Output JSON file name

    Returns:
        Dictionary with dataset statistics
    """
    dataset_path = Path(dataset_dir)

    summary = {
        'total_images': 0,
        'total_annotations': 0,
        'splits': {},
        'class_distribution': {}
    }

    for split in ['train', 'val', 'test']:
        split_path = dataset_path / split
        if not split_path.exists():
            continue

        images_dir = split_path / 'images'
        labels_dir = split_path / 'labels'

        if images_dir.exists():
            image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
            num_images = len(image_files)
            summary['total_images'] += num_images

            num_annotations = 0
            if labels_dir.exists():
                label_files = list(labels_dir.glob('*.txt'))
                num_annotations = len(label_files)

            summary['splits'][split] = {
                'images': num_images,
                'annotations': num_annotations
            }
            summary['total_annotations'] += num_annotations

    # Save summary
    output_path = dataset_path / output_file
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Dataset summary saved to: {output_path}")
    return summary


if __name__ == "__main__":
    # Example usage
    print("Utility functions for retinoblastoma detection")
    print("Import this module to use visualization and helper functions")

    # Example: Create visualizer
    viz = Visualizer(class_names=['retinoblastoma'])
    print(f"Initialized visualizer with {len(viz.class_names)} classes")
