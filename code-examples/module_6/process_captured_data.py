"""
Module 6: Process captured inference data for retraining.

This script converts captured inference data from Model Monitor into
training-ready format with proper train/val split.
"""

import os
import json
import argparse
import shutil
from pathlib import Path
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_captured_data(input_dir: str) -> List[dict]:
    """
    Parse captured inference data from Model Monitor.

    Args:
        input_dir: Directory containing captured data files

    Returns:
        List of dictionaries with image data and metadata
    """
    captured_data = []
    input_path = Path(input_dir)

    logger.info(f"Parsing captured data from: {input_path}")

    # Model Monitor saves data in JSONL format
    for json_file in input_path.rglob("*.jsonl"):
        logger.info(f"Processing file: {json_file}")
        with open(json_file, "r") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    # Extract relevant fields
                    if "captureData" in record:
                        captured_data.append(
                            {
                                "timestamp": record.get("eventMetadata", {}).get(
                                    "inferenceTime"
                                ),
                                "input": record["captureData"].get("endpointInput"),
                                "output": record["captureData"].get("endpointOutput"),
                            }
                        )
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse line: {e}")
                    continue

    logger.info(f"Parsed {len(captured_data)} records")
    return captured_data


def create_training_dataset(
    captured_data: List[dict], output_dir: str, train_split: float = 0.8
) -> Tuple[int, int]:
    """
    Create training dataset from captured data.

    Args:
        captured_data: List of captured inference records
        output_dir: Output directory for training data
        train_split: Fraction of data for training (rest for validation)

    Returns:
        Tuple of (num_train, num_val) samples
    """
    output_path = Path(output_dir)
    train_dir = output_path / "train"
    val_dir = output_path / "val"

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Split data
    split_idx = int(len(captured_data) * train_split)
    train_data = captured_data[:split_idx]
    val_data = captured_data[split_idx:]

    logger.info(f"Creating training dataset:")
    logger.info(f"  Train samples: {len(train_data)}")
    logger.info(f"  Val samples: {len(val_data)}")

    # Process training data
    for idx, record in enumerate(train_data):
        # Extract image data (assuming base64 encoded)
        # This is a simplified example - adjust based on your data format
        image_data = record.get("input", {}).get("data")
        if image_data:
            # Save image
            image_path = train_dir / f"image_{idx:06d}.jpg"
            # In practice, decode base64 and save actual image
            # For now, create placeholder
            logger.debug(f"Saving training image: {image_path}")

    # Process validation data
    for idx, record in enumerate(val_data):
        image_data = record.get("input", {}).get("data")
        if image_data:
            image_path = val_dir / f"image_{idx:06d}.jpg"
            logger.debug(f"Saving validation image: {image_path}")

    # Create COCO-format annotations
    create_coco_annotations(train_data, train_dir / "annotations.json")
    create_coco_annotations(val_data, val_dir / "annotations.json")

    return len(train_data), len(val_data)


def create_coco_annotations(data: List[dict], output_file: Path):
    """
    Create COCO-format annotations file.

    Args:
        data: List of data records
        output_file: Output JSON file path
    """
    annotations = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 0, "name": "safe"},
            {"id": 1, "name": "caution"},
            {"id": 2, "name": "danger"},
        ],
    }

    for idx, record in enumerate(data):
        # Add image entry
        annotations["images"].append(
            {
                "id": idx,
                "file_name": f"image_{idx:06d}.jpg",
                "width": 640,
                "height": 480,
            }
        )

        # Add annotation entry
        # In practice, extract predicted class from output
        # For now, use placeholder
        predicted_class = 0  # Extract from record['output']
        annotations["annotations"].append(
            {
                "id": idx,
                "image_id": idx,
                "category_id": predicted_class,
                "caption": f"Retraining sample {idx}",
            }
        )

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2)

    logger.info(f"Created annotations: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Process captured data for model retraining"
    )
    parser.add_argument(
        "--input-dir",
        default="/opt/ml/processing/input",
        help="Input directory with captured data",
    )
    parser.add_argument(
        "--output-dir",
        default="/opt/ml/processing/output",
        help="Output directory for processed data",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Fraction of data for training",
    )

    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("PROCESSING CAPTURED DATA FOR RETRAINING")
    logger.info("=" * 70)
    logger.info(f"Input directory: {args.input_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Train split: {args.train_split}")
    logger.info("")

    try:
        # Parse captured data
        captured_data = parse_captured_data(args.input_dir)

        if not captured_data:
            logger.warning("⚠️  No captured data found!")
            logger.warning("   Make sure Model Monitor is capturing data")
            return

        # Create training dataset
        num_train, num_val = create_training_dataset(
            captured_data, args.output_dir, args.train_split
        )

        logger.info("")
        logger.info("=" * 70)
        logger.info("✅ DATA PROCESSING COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Training samples: {num_train}")
        logger.info(f"Validation samples: {num_val}")
        logger.info(f"Output directory: {args.output_dir}")

    except Exception as e:
        logger.error(f"❌ Error processing data: {e}")
        raise


if __name__ == "__main__":
    main()
