"""
Medical-Specific Data Augmentation Module
Augmentation pipeline optimized for retinal fundus images with tumor detection.
Uses Albumentations library with bounding box support.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import json


class RetinalAugmentor:
    """
    Medical-specific augmentation pipeline for retinoblastoma detection.
    Handles both image transformations and bounding box annotations.
    """

    def __init__(
        self,
        image_size: int = 640,
        augmentation_level: str = "medium"
    ):
        """
        Initialize augmentation pipeline.

        Args:
            image_size: Target image size (square)
            augmentation_level: Augmentation intensity ('light', 'medium', 'advanced')
        """
        self.image_size = image_size
        self.augmentation_level = augmentation_level

        # Build appropriate pipeline based on level
        self.train_transform = self._build_train_pipeline(augmentation_level)
        self.val_transform = self._build_val_pipeline()

    def _build_train_pipeline(self, level: str) -> A.Compose:
        """
        Build training augmentation pipeline based on intensity level.

        Args:
            level: Augmentation intensity ('light', 'medium', 'advanced')

        Returns:
            Albumentations Compose object
        """
        if level == "light":
            transforms = [
                # Geometric transformations
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5),

                # Basic photometric
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),

                # Resize and normalize
                A.Resize(self.image_size, self.image_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]

        elif level == "medium":
            transforms = [
                # Geometric transformations
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.4),
                A.Rotate(limit=20, border_mode=cv2.BORDER_CONSTANT, p=0.6),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.15,
                    rotate_limit=20,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5
                ),

                # Photometric transformations
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
                A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.4),
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),

                # Noise and blur
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MotionBlur(blur_limit=5, p=1.0),
                ], p=0.3),

                # Resize and normalize
                A.Resize(self.image_size, self.image_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]

        else:  # advanced
            transforms = [
                # Geometric transformations
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=30, border_mode=cv2.BORDER_CONSTANT, p=0.7),
                A.ShiftScaleRotate(
                    shift_limit=0.15,
                    scale_limit=0.2,
                    rotate_limit=30,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.6
                ),
                A.ElasticTransform(
                    alpha=1,
                    sigma=50,
                    alpha_affine=50,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.3
                ),

                # Photometric transformations
                A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.7),
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
                A.RandomGamma(gamma_limit=(70, 130), p=0.4),
                A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.4),

                # Noise and blur
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 80.0), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.MotionBlur(blur_limit=7, p=1.0),
                    A.MedianBlur(blur_limit=7, p=1.0),
                ], p=0.4),

                # Advanced augmentations
                A.OneOf([
                    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=1.0),
                    A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=1.0),
                ], p=0.3),

                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    min_holes=1,
                    min_height=8,
                    min_width=8,
                    fill_value=0,
                    p=0.2
                ),

                # Resize and normalize
                A.Resize(self.image_size, self.image_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]

        # Use BboxParams for bounding box transformations
        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format='yolo',  # YOLO format: [x_center, y_center, width, height] normalized
                label_fields=['class_labels'],
                min_visibility=0.3  # Keep boxes with at least 30% visibility
            )
        )

    def _build_val_pipeline(self) -> A.Compose:
        """
        Build validation/test pipeline (only resize and normalize, no augmentation).

        Returns:
            Albumentations Compose object
        """
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def augment_image(
        self,
        image: np.ndarray,
        bboxes: List[List[float]],
        class_labels: List[int],
        is_train: bool = True
    ) -> Dict[str, Any]:
        """
        Apply augmentation to image and bounding boxes.

        Args:
            image: Input image (H, W, C) in RGB format
            bboxes: List of bounding boxes in YOLO format [[x_center, y_center, width, height], ...]
            class_labels: List of class labels corresponding to each bbox
            is_train: Whether to apply training augmentations (True) or validation only (False)

        Returns:
            Dictionary containing:
                - 'image': Augmented image
                - 'bboxes': Augmented bounding boxes
                - 'class_labels': Class labels (unchanged)

        Example:
            >>> augmentor = RetinalAugmentor()
            >>> result = augmentor.augment_image(img, [[0.5, 0.5, 0.2, 0.2]], [0])
            >>> augmented_img = result['image']
            >>> augmented_bboxes = result['bboxes']
        """
        transform = self.train_transform if is_train else self.val_transform

        try:
            transformed = transform(
                image=image,
                bboxes=bboxes,
                class_labels=class_labels
            )
            return {
                'image': transformed['image'],
                'bboxes': transformed['bboxes'],
                'class_labels': transformed['class_labels']
            }
        except Exception as e:
            print(f"Augmentation error: {e}")
            # Return original if augmentation fails
            return {
                'image': image,
                'bboxes': bboxes,
                'class_labels': class_labels
            }


def get_augmentation_pipeline(
    image_size: int = 640,
    augmentation_level: str = "medium",
    for_training: bool = True
) -> A.Compose:
    """
    Convenience function to get augmentation pipeline.

    Args:
        image_size: Target image size (square)
        augmentation_level: Augmentation intensity ('light', 'medium', 'advanced')
        for_training: Whether to return training pipeline (True) or validation (False)

    Returns:
        Albumentations Compose object

    Example:
        >>> train_aug = get_augmentation_pipeline(640, 'medium', for_training=True)
        >>> val_aug = get_augmentation_pipeline(640, 'medium', for_training=False)
    """
    augmentor = RetinalAugmentor(image_size, augmentation_level)
    return augmentor.train_transform if for_training else augmentor.val_transform


def augment_dataset(
    image_dir: str,
    annotation_file: str,
    output_dir: str,
    num_augmentations: int = 5,
    augmentation_level: str = "medium",
    image_size: int = 640
) -> None:
    """
    Generate augmented versions of entire dataset.

    Args:
        image_dir: Directory containing original images
        annotation_file: Path to YOLO format annotation file (or COCO JSON)
        output_dir: Directory to save augmented images and annotations
        num_augmentations: Number of augmented versions to generate per image
        augmentation_level: Augmentation intensity
        image_size: Target image size

    Example:
        >>> augment_dataset('images/', 'labels.txt', 'augmented/', num_augmentations=5)
    """
    from tqdm import tqdm

    augmentor = RetinalAugmentor(image_size, augmentation_level)

    # Create output directories
    output_path = Path(output_dir)
    output_images = output_path / 'images'
    output_labels = output_path / 'labels'
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    # Load annotations (assuming YOLO format)
    image_path = Path(image_dir)
    image_files = list(image_path.glob('*.jpg')) + list(image_path.glob('*.png'))

    print(f"Found {len(image_files)} images to augment")
    print(f"Generating {num_augmentations} augmented versions per image")

    for img_file in tqdm(image_files, desc="Augmenting dataset"):
        # Read image
        image = cv2.imread(str(img_file))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Read corresponding YOLO annotation
        label_file = img_file.with_suffix('.txt')
        if not label_file.exists():
            print(f"Warning: No label file for {img_file.name}, skipping...")
            continue

        with open(label_file, 'r') as f:
            lines = f.readlines()

        bboxes = []
        class_labels = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                x_center, y_center, width, height = map(float, parts[1:5])
                bboxes.append([x_center, y_center, width, height])
                class_labels.append(class_id)

        # Generate augmented versions
        for aug_idx in range(num_augmentations):
            result = augmentor.augment_image(image, bboxes, class_labels, is_train=True)

            # Save augmented image
            aug_img_name = f"{img_file.stem}_aug{aug_idx}{img_file.suffix}"
            aug_img_path = output_images / aug_img_name

            aug_image = result['image']
            # Denormalize and convert back to uint8
            aug_image = (aug_image * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255
            aug_image = aug_image.clip(0, 255).astype(np.uint8)
            aug_image = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)

            cv2.imwrite(str(aug_img_path), aug_image)

            # Save augmented annotations
            aug_label_path = output_labels / f"{img_file.stem}_aug{aug_idx}.txt"
            with open(aug_label_path, 'w') as f:
                for bbox, class_label in zip(result['bboxes'], result['class_labels']):
                    f.write(f"{class_label} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")

    print(f"\nAugmentation complete! Generated {len(image_files) * num_augmentations} augmented images")
    print(f"Images saved to: {output_images}")
    print(f"Labels saved to: {output_labels}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Augment retinal image dataset for YOLOv8 training")
    parser.add_argument('--image-dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--annotation-file', type=str, help='Path to annotation file (optional)')
    parser.add_argument('--output-dir', type=str, required=True, help='Output directory for augmented data')
    parser.add_argument('--num-aug', type=int, default=5, help='Number of augmentations per image')
    parser.add_argument('--level', type=str, default='medium', choices=['light', 'medium', 'advanced'],
                        help='Augmentation intensity level')
    parser.add_argument('--size', type=int, default=640, help='Target image size')

    args = parser.parse_args()

    augment_dataset(
        args.image_dir,
        args.annotation_file,
        args.output_dir,
        args.num_aug,
        args.level,
        args.size
    )
