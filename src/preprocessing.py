"""
Retinal Image Preprocessing Module
Handles CLAHE enhancement, normalization, and vessel enhancement for retinoblastoma detection.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Union
from tqdm import tqdm
import os


class RetinalPreprocessor:
    """
    Comprehensive preprocessing pipeline for retinal fundus images.
    Optimized for retinoblastoma detection with focus on tumor visibility enhancement.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        apply_clahe: bool = True,
        apply_vessel_enhancement: bool = True,
        normalize: bool = True
    ):
        """
        Initialize the preprocessor with configuration.

        Args:
            target_size: Target image size (width, height) for model input
            apply_clahe: Whether to apply CLAHE for contrast enhancement
            apply_vessel_enhancement: Whether to enhance retinal vessels
            normalize: Whether to normalize pixel values to [0, 1]
        """
        self.target_size = target_size
        self.apply_clahe = apply_clahe
        self.apply_vessel_enhancement = apply_vessel_enhancement
        self.normalize = normalize

        # CLAHE parameters optimized for retinal images
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def preprocess_image(
        self,
        image: Union[str, np.ndarray],
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Apply full preprocessing pipeline to a single retinal image.

        Args:
            image: Input image (file path or numpy array)
            save_path: Optional path to save preprocessed image

        Returns:
            Preprocessed image as numpy array
        """
        # Load image if path is provided
        if isinstance(image, str):
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"Failed to load image from {image}")
        else:
            img = image.copy()

        # Convert to RGB if needed (OpenCV loads as BGR)
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Step 1: Resize to target size
        img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)

        # Step 2: Apply CLAHE for contrast enhancement
        if self.apply_clahe:
            img = self._apply_clahe(img)

        # Step 3: Vessel enhancement (optional)
        if self.apply_vessel_enhancement:
            img = self._enhance_vessels(img)

        # Step 4: Normalize pixel values
        if self.normalize:
            img = img.astype(np.float32) / 255.0

        # Save if path provided
        if save_path:
            self._save_image(img, save_path)

        return img

    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
        Applied to LAB color space L-channel for better results on color fundus images.

        Args:
            image: Input RGB image

        Returns:
            CLAHE-enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

        # Split channels
        l_channel, a_channel, b_channel = cv2.split(lab)

        # Apply CLAHE to L-channel
        l_channel = self.clahe.apply(l_channel)

        # Merge channels
        enhanced_lab = cv2.merge([l_channel, a_channel, b_channel])

        # Convert back to RGB
        enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

        return enhanced_rgb

    def _enhance_vessels(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance retinal blood vessels using morphological operations.
        Helps YOLOv8 better distinguish between vessels and tumor regions.

        Args:
            image: Input RGB image

        Returns:
            Vessel-enhanced image
        """
        # Convert to grayscale for vessel detection
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # Apply morphological opening to extract vessels
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        morph = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)

        # Enhance vessels by subtracting morphological opening
        vessel_enhanced = cv2.subtract(gray, morph)

        # Apply Gaussian blur to reduce noise
        vessel_enhanced = cv2.GaussianBlur(vessel_enhanced, (5, 5), 0)

        # Merge back with original image
        # Increase green channel (vessels appear in green channel)
        enhanced_image = image.copy()
        if len(image.shape) == 3:
            enhanced_image[:, :, 1] = cv2.addWeighted(
                enhanced_image[:, :, 1], 0.7, vessel_enhanced, 0.3, 0
            )

        return enhanced_image

    def _save_image(self, image: np.ndarray, save_path: str) -> None:
        """
        Save preprocessed image to disk.

        Args:
            image: Image to save
            save_path: Destination path
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Denormalize if needed
        if self.normalize and image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)

        # Convert RGB to BGR for OpenCV saving
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        cv2.imwrite(save_path, image)

    def batch_preprocess(
        self,
        input_dir: str,
        output_dir: str,
        image_extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    ) -> None:
        """
        Preprocess all images in a directory.

        Args:
            input_dir: Directory containing raw retinal images
            output_dir: Directory to save preprocessed images
            image_extensions: Tuple of valid image file extensions
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Find all image files
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(input_path.rglob(f'*{ext}')))
            image_files.extend(list(input_path.rglob(f'*{ext.upper()}')))

        print(f"Found {len(image_files)} images to preprocess")

        # Process each image
        for img_path in tqdm(image_files, desc="Preprocessing images"):
            # Maintain directory structure
            relative_path = img_path.relative_to(input_path)
            save_path = output_path / relative_path

            try:
                self.preprocess_image(str(img_path), str(save_path))
            except Exception as e:
                print(f"Error processing {img_path}: {e}")

        print(f"Preprocessing complete! Images saved to {output_dir}")


def preprocess_retinal_image(
    image_path: str,
    output_path: Optional[str] = None,
    target_size: Tuple[int, int] = (640, 640),
    apply_clahe: bool = True,
    apply_vessel_enhancement: bool = True,
    normalize: bool = True
) -> np.ndarray:
    """
    Convenience function to preprocess a single retinal image.

    Args:
        image_path: Path to input image
        output_path: Optional path to save preprocessed image
        target_size: Target image size (width, height)
        apply_clahe: Whether to apply CLAHE
        apply_vessel_enhancement: Whether to enhance vessels
        normalize: Whether to normalize to [0, 1]

    Returns:
        Preprocessed image as numpy array

    Example:
        >>> processed = preprocess_retinal_image('fundus.jpg', 'processed.jpg')
    """
    preprocessor = RetinalPreprocessor(
        target_size=target_size,
        apply_clahe=apply_clahe,
        apply_vessel_enhancement=apply_vessel_enhancement,
        normalize=normalize
    )
    return preprocessor.preprocess_image(image_path, output_path)


def batch_preprocess(
    input_dir: str,
    output_dir: str,
    target_size: Tuple[int, int] = (640, 640),
    apply_clahe: bool = True,
    apply_vessel_enhancement: bool = True,
    normalize: bool = True
) -> None:
    """
    Convenience function to batch preprocess all images in a directory.

    Args:
        input_dir: Directory containing raw images
        output_dir: Directory to save preprocessed images
        target_size: Target image size (width, height)
        apply_clahe: Whether to apply CLAHE
        apply_vessel_enhancement: Whether to enhance vessels
        normalize: Whether to normalize to [0, 1]

    Example:
        >>> batch_preprocess('raw_data/', 'preprocessed_data/')
    """
    preprocessor = RetinalPreprocessor(
        target_size=target_size,
        apply_clahe=apply_clahe,
        apply_vessel_enhancement=apply_vessel_enhancement,
        normalize=normalize
    )
    preprocessor.batch_preprocess(input_dir, output_dir)


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess retinal images for retinoblastoma detection")
    parser.add_argument('--input', type=str, required=True, help='Input directory or image path')
    parser.add_argument('--output', type=str, required=True, help='Output directory or image path')
    parser.add_argument('--size', type=int, default=640, help='Target image size (square)')
    parser.add_argument('--no-clahe', action='store_true', help='Disable CLAHE')
    parser.add_argument('--no-vessel', action='store_true', help='Disable vessel enhancement')
    parser.add_argument('--no-normalize', action='store_true', help='Disable normalization')

    args = parser.parse_args()

    # Check if input is directory or file
    input_path = Path(args.input)

    if input_path.is_dir():
        # Batch processing
        batch_preprocess(
            args.input,
            args.output,
            target_size=(args.size, args.size),
            apply_clahe=not args.no_clahe,
            apply_vessel_enhancement=not args.no_vessel,
            normalize=not args.no_normalize
        )
    else:
        # Single image processing
        preprocess_retinal_image(
            args.input,
            args.output,
            target_size=(args.size, args.size),
            apply_clahe=not args.no_clahe,
            apply_vessel_enhancement=not args.no_vessel,
            normalize=not args.no_normalize
        )
        print(f"Image preprocessed and saved to {args.output}")
