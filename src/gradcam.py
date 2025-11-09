"""
Grad-CAM Based Pseudo Bounding Box Generation
Weakly supervised learning to convert classification labels to object detection annotations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import json


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for localizing regions of interest.
    Used to generate pseudo-bounding boxes from classification models.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize Grad-CAM.

        Args:
            model: PyTorch classification model
            target_layer: Target convolutional layer for activation extraction
            device: Device to run inference on
        """
        self.model = model.to(device)
        self.target_layer = target_layer
        self.device = device

        self.gradients = None
        self.activations = None

        # Register hooks
        self._register_hooks()

        # Image preprocessing
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _register_hooks(self):
        """Register forward and backward hooks on target layer."""

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(
        self,
        image: Image.Image,
        class_idx: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Class Activation Map for an image.

        Args:
            image: Input PIL image
            class_idx: Target class index (None for predicted class)

        Returns:
            CAM heatmap as numpy array (H, W)
        """
        self.model.eval()

        # Preprocess image
        input_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        # Forward pass
        output = self.model(input_tensor)

        # Use predicted class if not specified
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Backward pass
        self.model.zero_grad()
        class_score = output[:, class_idx]
        class_score.backward()

        # Generate CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)

        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)

        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=0)  # (H, W)

        # ReLU to keep only positive influences
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # Resize to original image size
        cam = cv2.resize(cam, (image.width, image.height))

        return cam

    def cam_to_bbox(
        self,
        cam: np.ndarray,
        threshold: float = 0.5,
        min_area: int = 100
    ) -> List[List[int]]:
        """
        Convert CAM heatmap to bounding boxes using contour detection.

        Args:
            cam: Class Activation Map (H, W)
            threshold: Threshold for binarization (0.0 to 1.0)
            min_area: Minimum contour area to consider as valid detection

        Returns:
            List of bounding boxes [[x_min, y_min, x_max, y_max], ...]
        """
        # Threshold CAM
        binary_map = (cam > threshold).astype(np.uint8) * 255

        # Find contours
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bboxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            bboxes.append([x, y, x + w, y + h])

        return bboxes

    @staticmethod
    def bbox_to_yolo(
        bboxes: List[List[int]],
        image_width: int,
        image_height: int
    ) -> List[List[float]]:
        """
        Convert bounding boxes from [x_min, y_min, x_max, y_max] to YOLO format.

        Args:
            bboxes: List of bboxes in [x_min, y_min, x_max, y_max] format
            image_width: Image width
            image_height: Image height

        Returns:
            List of YOLO format bboxes [[x_center, y_center, width, height], ...]
                All values normalized to [0, 1]
        """
        yolo_bboxes = []
        for bbox in bboxes:
            x_min, y_min, x_max, y_max = bbox

            # Calculate center and dimensions
            x_center = (x_min + x_max) / 2.0 / image_width
            y_center = (y_min + y_max) / 2.0 / image_height
            width = (x_max - x_min) / image_width
            height = (y_max - y_min) / image_height

            yolo_bboxes.append([x_center, y_center, width, height])

        return yolo_bboxes


class PseudoBBoxGenerator:
    """
    High-level class for generating pseudo bounding boxes from classification dataset.
    """

    def __init__(
        self,
        model_name: str = 'resnet50',
        pretrained: bool = True,
        num_classes: int = 2,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize pseudo bbox generator.

        Args:
            model_name: Name of the backbone model ('resnet50', 'resnet101', 'efficientnet_b0', etc.)
            pretrained: Whether to use pretrained weights
            num_classes: Number of classes in classification task
            device: Device to use
        """
        self.device = device
        self.num_classes = num_classes

        # Load model
        self.model = self._load_model(model_name, pretrained, num_classes)
        self.target_layer = self._get_target_layer(model_name)

        # Initialize Grad-CAM
        self.gradcam = GradCAM(self.model, self.target_layer, device)

    def _load_model(self, model_name: str, pretrained: bool, num_classes: int) -> nn.Module:
        """Load classification model."""
        if model_name == 'resnet50':
            model = models.resnet50(pretrained=pretrained)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == 'resnet101':
            model = models.resnet101(pretrained=pretrained)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=pretrained)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        return model

    def _get_target_layer(self, model_name: str) -> nn.Module:
        """Get target layer for Grad-CAM based on model architecture."""
        if 'resnet' in model_name:
            return self.model.layer4[-1]
        elif 'efficientnet' in model_name:
            return self.model.features[-1]
        else:
            raise ValueError(f"Unknown target layer for {model_name}")

    def generate_pseudo_bbox(
        self,
        image_path: str,
        class_idx: int = 1,
        threshold: float = 0.5,
        min_area: int = 100
    ) -> Dict[str, any]:
        """
        Generate pseudo bounding box for a single image.

        Args:
            image_path: Path to input image
            class_idx: Target class (1 for retinoblastoma positive)
            threshold: CAM threshold for bbox generation
            min_area: Minimum bbox area

        Returns:
            Dictionary containing:
                - 'image_path': Original image path
                - 'bboxes_yolo': List of YOLO format bboxes
                - 'bboxes_xyxy': List of [x_min, y_min, x_max, y_max] bboxes
                - 'cam': Class activation map
        """
        # Load image
        image = Image.open(image_path).convert('RGB')

        # Generate CAM
        cam = self.gradcam.generate_cam(image, class_idx)

        # Convert CAM to bounding boxes
        bboxes_xyxy = self.gradcam.cam_to_bbox(cam, threshold, min_area)

        # Convert to YOLO format
        bboxes_yolo = self.gradcam.bbox_to_yolo(bboxes_xyxy, image.width, image.height)

        return {
            'image_path': image_path,
            'bboxes_yolo': bboxes_yolo,
            'bboxes_xyxy': bboxes_xyxy,
            'cam': cam
        }

    def process_dataset(
        self,
        image_dir: str,
        output_dir: str,
        class_idx: int = 1,
        threshold: float = 0.5,
        min_area: int = 100,
        save_visualizations: bool = True
    ) -> None:
        """
        Generate pseudo bounding boxes for entire dataset.

        Args:
            image_dir: Directory containing classification images
            output_dir: Directory to save YOLO annotations and visualizations
            class_idx: Target class
            threshold: CAM threshold
            min_area: Minimum bbox area
            save_visualizations: Whether to save CAM visualizations
        """
        output_path = Path(output_dir)
        labels_dir = output_path / 'labels'
        labels_dir.mkdir(parents=True, exist_ok=True)

        if save_visualizations:
            viz_dir = output_path / 'visualizations'
            viz_dir.mkdir(parents=True, exist_ok=True)

        # Find all images
        image_path = Path(image_dir)
        image_files = list(image_path.glob('*.jpg')) + list(image_path.glob('*.png'))

        print(f"Processing {len(image_files)} images...")

        results = []
        for img_file in tqdm(image_files, desc="Generating pseudo bboxes"):
            try:
                result = self.generate_pseudo_bbox(
                    str(img_file),
                    class_idx=class_idx,
                    threshold=threshold,
                    min_area=min_area
                )

                # Save YOLO annotation
                label_file = labels_dir / f"{img_file.stem}.txt"
                with open(label_file, 'w') as f:
                    for bbox in result['bboxes_yolo']:
                        f.write(f"{class_idx} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")

                # Save visualization
                if save_visualizations:
                    self._save_visualization(
                        str(img_file),
                        result['cam'],
                        result['bboxes_xyxy'],
                        str(viz_dir / img_file.name)
                    )

                results.append({
                    'image': img_file.name,
                    'num_bboxes': len(result['bboxes_yolo']),
                    'bboxes': result['bboxes_yolo']
                })

            except Exception as e:
                print(f"Error processing {img_file}: {e}")

        # Save summary
        summary_file = output_path / 'generation_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\nGeneration complete!")
        print(f"Labels saved to: {labels_dir}")
        if save_visualizations:
            print(f"Visualizations saved to: {viz_dir}")
        print(f"Summary saved to: {summary_file}")

    def _save_visualization(
        self,
        image_path: str,
        cam: np.ndarray,
        bboxes: List[List[int]],
        output_path: str
    ) -> None:
        """Save CAM heatmap overlay with bounding boxes."""
        # Read original image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Create heatmap overlay
        heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Overlay heatmap on image
        overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)

        # Draw bounding boxes
        for bbox in bboxes:
            x_min, y_min, x_max, y_max = bbox
            cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        # Save
        overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, overlay)


def generate_pseudo_boxes(
    image_dir: str,
    output_dir: str,
    model_path: Optional[str] = None,
    threshold: float = 0.5,
    class_idx: int = 1
) -> None:
    """
    Convenience function to generate pseudo bounding boxes.

    Args:
        image_dir: Directory with classification images (RB positive cases)
        output_dir: Output directory for YOLO annotations
        model_path: Optional path to trained classification model checkpoint
        threshold: CAM threshold for bbox generation
        class_idx: Target class (1 for RB positive)

    Example:
        >>> generate_pseudo_boxes('rb_positive/', 'pseudo_labels/', threshold=0.5)
    """
    generator = PseudoBBoxGenerator()

    # Load trained model if provided
    if model_path:
        generator.model.load_state_dict(torch.load(model_path))

    generator.process_dataset(image_dir, output_dir, class_idx, threshold)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate pseudo bounding boxes using Grad-CAM")
    parser.add_argument('--image-dir', type=str, required=True, help='Directory with positive class images')
    parser.add_argument('--output-dir', type=str, required=True, help='Output directory for annotations')
    parser.add_argument('--model-path', type=str, help='Path to trained classification model checkpoint')
    parser.add_argument('--threshold', type=float, default=0.5, help='CAM threshold (0.0-1.0)')
    parser.add_argument('--min-area', type=int, default=100, help='Minimum bbox area in pixels')
    parser.add_argument('--class-idx', type=int, default=1, help='Target class index')
    parser.add_argument('--model-name', type=str, default='resnet50', help='Backbone model name')

    args = parser.parse_args()

    generator = PseudoBBoxGenerator(model_name=args.model_name)

    if args.model_path:
        generator.model.load_state_dict(torch.load(args.model_path))

    generator.process_dataset(
        args.image_dir,
        args.output_dir,
        class_idx=args.class_idx,
        threshold=args.threshold,
        min_area=args.min_area
    )
