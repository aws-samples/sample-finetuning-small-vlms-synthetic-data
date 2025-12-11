#!/usr/bin/env python3
"""
Module 3: Cosmos Drive Dreams - Convert to FiftyOne Format

Converts downloaded Cosmos-Drive-Dreams data to FiftyOne dataset format
for visualization, curation, and integration with the training pipeline.

Usage:
    python code-examples/module_3/cosmos_dreams_to_fiftyone.py \
        --input-dir data/cosmos_dreams/raw \
        --output-dir data/cosmos_dreams/fiftyone \
        --dataset-name cosmos_dreams_sample
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

try:
    import fiftyone as fo
    import fiftyone.utils.coco as fouc
except ImportError:
    print("❌ FiftyOne not installed. Install with: pip install fiftyone")
    exit(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_captions(captions_dir: Path) -> Dict[str, str]:
    """Load caption files and map to clip/image identifiers."""
    captions = {}
    
    if not captions_dir.exists():
        logger.warning(f"Captions directory not found: {captions_dir}")
        return captions
    
    for caption_file in captions_dir.glob("*.json"):
        try:
            with open(caption_file, 'r') as f:
                caption_data = json.load(f)
                # Extract clip ID from filename
                clip_id = caption_file.stem
                # Handle different caption formats
                if isinstance(caption_data, dict):
                    captions[clip_id] = caption_data.get("caption", caption_data.get("text", ""))
                elif isinstance(caption_data, str):
                    captions[clip_id] = caption_data
        except Exception as e:
            logger.warning(f"Could not load caption {caption_file}: {e}")
    
    return captions


def load_object_info(object_info_dir: Path) -> Dict[str, List[Dict]]:
    """Load object information (bounding boxes, labels, etc.)."""
    object_info = {}
    
    if not object_info_dir.exists():
        logger.warning(f"Object info directory not found: {object_info_dir}")
        return object_info
    
    for info_file in object_info_dir.glob("*.json"):
        try:
            with open(info_file, 'r') as f:
                data = json.load(f)
                clip_id = info_file.stem
                object_info[clip_id] = data if isinstance(data, list) else [data]
        except Exception as e:
            logger.warning(f"Could not load object info {info_file}: {e}")
    
    return object_info


def create_fiftyone_dataset(
    input_dir: Path,
    dataset_name: str,
    output_dir: Optional[Path] = None,
) -> fo.Dataset:
    """
    Create a FiftyOne dataset from Cosmos-Drive-Dreams structure.
    
    Args:
        input_dir: Root directory of downloaded Cosmos-Drive-Dreams data
        dataset_name: Name for the FiftyOne dataset
        output_dir: Optional directory to export dataset
    
    Returns:
        FiftyOne dataset object
    """
    logger.info("=" * 60)
    logger.info("Converting Cosmos-Drive-Dreams to FiftyOne Format")
    logger.info("=" * 60)
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Dataset name: {dataset_name}")
    logger.info()
    
    # Check if dataset already exists
    if dataset_name in fo.list_datasets():
        logger.info(f"Dataset '{dataset_name}' already exists. Loading...")
        dataset = fo.load_dataset(dataset_name)
        logger.info(f"✓ Loaded existing dataset with {len(dataset)} samples")
        return dataset
    
    # Create new dataset
    dataset = fo.Dataset(dataset_name)
    
    # Load metadata
    captions_dir = input_dir / "captions"
    object_info_dir = input_dir / "all_object_info"
    
    captions = load_captions(captions_dir)
    object_info = load_object_info(object_info_dir)
    
    logger.info(f"Loaded {len(captions)} captions")
    logger.info(f"Loaded {len(object_info)} object info files")
    
    # Find image files (check common locations)
    # Cosmos-Drive-Dreams may have images in various subdirectories
    image_extensions = {".jpg", ".jpeg", ".png"}
    image_files = []
    
    # Look for images in cosmos_synthetic if available
    synthetic_dir = input_dir / "cosmos_synthetic"
    if synthetic_dir.exists():
        for img_file in synthetic_dir.rglob("*"):
            if img_file.suffix.lower() in image_extensions:
                image_files.append(img_file)
    
    # If no synthetic images, look for other image sources
    if not image_files:
        for img_file in input_dir.rglob("*"):
            if img_file.suffix.lower() in image_extensions and "synthetic" in str(img_file):
                image_files.append(img_file)
    
    logger.info(f"Found {len(image_files)} image files")
    
    if not image_files:
        logger.warning("⚠️  No images found. Creating dataset structure only.")
        logger.warning("   You may need to generate synthetic images first.")
        return dataset
    
    # Add samples to dataset
    logger.info("Adding samples to dataset...")
    
    for img_file in image_files:
        try:
            # Extract clip/image identifier
            clip_id = img_file.stem.split('_')[0]
            
            # Create sample
            sample = fo.Sample(filepath=str(img_file))
            
            # Add caption if available
            if clip_id in captions:
                sample["caption"] = captions[clip_id]
                sample.tags.append("has_caption")
            
            # Add object detections if available
            if clip_id in object_info:
                detections = []
                for obj in object_info[clip_id]:
                    # Parse object info (format may vary)
                    if "bbox" in obj or "bounding_box" in obj:
                        bbox = obj.get("bbox") or obj.get("bounding_box")
                        label = obj.get("label") or obj.get("class") or "object"
                        confidence = obj.get("confidence", 1.0)
                        
                        # Convert to FiftyOne format
                        # Assuming COCO format: [x, y, width, height]
                        if len(bbox) == 4:
                            x, y, w, h = bbox
                            detections.append(
                                fo.Detection(
                                    label=label,
                                    bounding_box=[x, y, w, h],
                                    confidence=confidence,
                                )
                            )
                
                if detections:
                    sample["detections"] = fo.Detections(detections=detections)
                    sample.tags.append("has_detections")
            
            # Add metadata
            sample["clip_id"] = clip_id
            sample["source"] = "cosmos_drive_dreams"
            
            dataset.add_sample(sample)
            
        except Exception as e:
            logger.warning(f"Could not add sample {img_file}: {e}")
    
    logger.info(f"✓ Created dataset with {len(dataset)} samples")
    
    # Export if output directory specified
    if output_dir:
        logger.info(f"Exporting to: {output_dir}")
        dataset.export(
            export_dir=str(output_dir),
            dataset_type=fo.types.COCODetectionDataset,
            label_field="detections",
        )
        logger.info("✓ Export complete")
    
    return dataset


def main():
    parser = argparse.ArgumentParser(
        description="Convert Cosmos-Drive-Dreams data to FiftyOne format"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Input directory with downloaded Cosmos-Drive-Dreams data",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="cosmos_dreams_sample",
        help="Name for the FiftyOne dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Optional: Export dataset to this directory (COCO format)",
    )
    parser.add_argument(
        "--launch-app",
        action="store_true",
        help="Launch FiftyOne app to visualize dataset",
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        return 1
    
    # Create dataset
    dataset = create_fiftyone_dataset(
        input_dir,
        args.dataset_name,
        Path(args.output_dir) if args.output_dir else None,
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("Dataset Summary")
    print("=" * 60)
    print(f"Dataset: {dataset.name}")
    print(f"Samples: {len(dataset)}")
    print(f"Tags: {dataset.distinct('tags')}")
    
    if "caption" in dataset.get_field_schema():
        print(f"Samples with captions: {len(dataset.exists('caption'))}")
    
    if "detections" in dataset.get_field_schema():
        print(f"Samples with detections: {len(dataset.exists('detections'))}")
    
    # Launch app if requested
    if args.launch_app:
        logger.info("\n🚀 Launching FiftyOne app...")
        session = fo.launch_app(dataset)
        input("Press Enter to close the app...")
        session.close()
    
    print("\n✅ Conversion complete!")
    print("\nNext steps:")
    print("  1. Review dataset in FiftyOne app")
    print("  2. Curate and filter samples")
    print("  3. Export for Module 4 training")
    print("  4. Export to Qwen format: python code-examples/module_3/export_to_qwen_jsonl.py")
    print("  5. Train: python code-examples/module_4/train_qwen_vl.py")
    
    return 0


if __name__ == "__main__":
    exit(main())


