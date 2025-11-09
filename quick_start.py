"""
Quick Start Script for Retinoblastoma Detection System

This script demonstrates the complete pipeline from data preprocessing to model training.
Modify the paths and parameters according to your dataset.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append('src')

from preprocessing import batch_preprocess
from augmentation import augment_dataset
from train_yolov8 import train_model


def main():
    print("=" * 70)
    print("Retinoblastoma Detection System - Quick Start")
    print("=" * 70)

    # Configuration
    # ============================================================================
    # MODIFY THESE PATHS ACCORDING TO YOUR DATASET
    RAW_IMAGES_DIR = 'path/to/your/raw/images'
    RAW_LABELS_DIR = 'path/to/your/labels'

    PREPROCESSED_DIR = 'preprocessed_data'
    AUGMENTED_DIR = 'augmented_data'
    DATASET_DIR = 'final_dataset'

    # Training parameters
    MODEL_SIZE = 'm'  # Options: 'n', 's', 'm', 'l', 'x'
    EPOCHS = 100
    BATCH_SIZE = 16
    IMAGE_SIZE = 640
    # ============================================================================

    # Check if paths exist
    if not Path(RAW_IMAGES_DIR).exists():
        print(f"\n❌ Error: Image directory not found: {RAW_IMAGES_DIR}")
        print("\nPlease update the paths in quick_start.py:")
        print("  - RAW_IMAGES_DIR: Directory containing your retinal images")
        print("  - RAW_LABELS_DIR: Directory containing YOLO format labels")
        print("\nFor more information, see README.md")
        return

    # Step 1: Data Preprocessing
    # ============================================================================
    print("\n" + "=" * 70)
    print("STEP 1: Data Preprocessing")
    print("=" * 70)
    print(f"Input: {RAW_IMAGES_DIR}")
    print(f"Output: {PREPROCESSED_DIR}")
    print("Applying CLAHE enhancement and vessel enhancement...")

    try:
        batch_preprocess(
            input_dir=RAW_IMAGES_DIR,
            output_dir=PREPROCESSED_DIR,
            target_size=(IMAGE_SIZE, IMAGE_SIZE),
            apply_clahe=True,
            apply_vessel_enhancement=True,
            normalize=False  # Don't normalize yet, will be done during augmentation
        )
        print("✓ Preprocessing complete!")
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        return

    # Step 2: Data Augmentation (Optional but Recommended)
    # ============================================================================
    print("\n" + "=" * 70)
    print("STEP 2: Data Augmentation")
    print("=" * 70)
    print(f"Input: {PREPROCESSED_DIR}")
    print(f"Output: {AUGMENTED_DIR}")
    print("Generating 5 augmented versions per image...")

    user_input = input("\nDo you want to perform data augmentation? (y/n): ").lower()

    if user_input == 'y':
        try:
            # Note: This assumes you have labels in YOLO format
            augment_dataset(
                image_dir=PREPROCESSED_DIR,
                annotation_file=RAW_LABELS_DIR,  # Will look for .txt files matching image names
                output_dir=AUGMENTED_DIR,
                num_augmentations=5,
                augmentation_level='medium',
                image_size=IMAGE_SIZE
            )
            print("✓ Augmentation complete!")
            images_for_training = AUGMENTED_DIR + '/images'
            labels_for_training = AUGMENTED_DIR + '/labels'
        except Exception as e:
            print(f"⚠ Augmentation failed: {e}")
            print("Proceeding with preprocessed data only...")
            images_for_training = PREPROCESSED_DIR
            labels_for_training = RAW_LABELS_DIR
    else:
        print("Skipping augmentation...")
        images_for_training = PREPROCESSED_DIR
        labels_for_training = RAW_LABELS_DIR

    # Step 3: Model Training
    # ============================================================================
    print("\n" + "=" * 70)
    print("STEP 3: Model Training")
    print("=" * 70)
    print(f"Model: YOLOv8{MODEL_SIZE.upper()}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Image Size: {IMAGE_SIZE}")
    print("")

    user_input = input("Start training? (y/n): ").lower()

    if user_input == 'y':
        try:
            detector = train_model(
                data_path=DATASET_DIR,
                images_dir=images_for_training,
                labels_dir=labels_for_training,
                model_size=MODEL_SIZE,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                imgsz=IMAGE_SIZE,
                class_names=['retinoblastoma']
            )

            print("\n" + "=" * 70)
            print("✓ TRAINING COMPLETE!")
            print("=" * 70)
            print(f"\nModel saved in: runs/train_*/retinoblastoma_detector/weights/")
            print("\nNext steps:")
            print("1. Review training results in runs/train_*/")
            print("2. Open notebooks/03_training_visualization.ipynb for analysis")
            print("3. Test the model on new images")
            print("4. Export model for deployment")

        except Exception as e:
            print(f"\n❌ Training failed: {e}")
            print("\nTroubleshooting:")
            print("- Check if you have enough GPU memory (reduce batch_size if needed)")
            print("- Verify dataset format (YOLO format: class_id x_center y_center width height)")
            print("- Ensure labels directory matches images directory")
            return
    else:
        print("Training cancelled.")

    print("\n" + "=" * 70)
    print("Quick Start Complete!")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        print("\nFor help, see README.md or check the Jupyter notebooks.")
        sys.exit(1)
