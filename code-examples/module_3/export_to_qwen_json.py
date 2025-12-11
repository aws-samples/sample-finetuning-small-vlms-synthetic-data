#!/usr/bin/env python3
"""
Export FiftyOne Cosmos dataset to Qwen JSON format.

This script exports the Cosmos dataset to JSON files with train/val splits
in the format expected by Qwen training.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import shutil
from typing import Any, Dict, List

import fiftyone as fo
from tqdm import tqdm
from termcolor import cprint


def export_dataset_to_json(
    dataset_name: str,
    output_dir: pathlib.Path,
    train_split: float = 0.8,
    seed: int = 42,
    instruction: str = "Describe the scene and identify any hazards.",
) -> None:
    """
    Export FiftyOne dataset to JSON format for Qwen training.
    
    Args:
        dataset_name: Name of the FiftyOne dataset
        output_dir: Output directory for JSON files and images folder
        train_split: Fraction of data to use for training (default: 0.8)
        seed: Random seed for reproducibility
        instruction: Instruction text to use for all samples
    """
    # Load dataset
    try:
        dataset = fo.load_dataset(dataset_name)
    except Exception as e:
        raise SystemExit(f"ERROR: Could not load dataset '{dataset_name}': {e}")
    
    cprint(f"Loaded dataset '{dataset_name}' with {dataset.count()} samples", "blue")
    
    # Check if caption field exists
    schema = dataset.get_field_schema()
    if "caption" not in schema:
        raise SystemExit(
            "ERROR: Dataset does not have a 'caption' field. "
            "Please ensure captions are loaded in the dataset."
        )
    
    # Create images directory
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect all samples with captions
    samples_data = []
    skipped = 0
    
    cprint("Collecting samples and copying images...", "blue")
    for sample_idx, sample in enumerate(tqdm(dataset, desc="Processing samples")):
        # Get filepath
        filepath = sample.filepath
        if not filepath:
            skipped += 1
            continue
        
        # Get caption
        caption = sample.caption
        if not caption:
            skipped += 1
            continue
        
        # Copy image to images folder with a simple name
        source_path = pathlib.Path(filepath)
        if not source_path.exists():
            skipped += 1
            continue
        
        # Generate relative image path: images/000001.jpg, images/000002.jpg, etc.
        image_filename = f"{sample_idx:06d}{source_path.suffix}"
        relative_image_path = f"images/{image_filename}"
        dest_path = images_dir / image_filename
        
        # Copy image
        try:
            shutil.copy2(source_path, dest_path)
        except Exception as e:
            cprint(f"Warning: Could not copy {source_path} to {dest_path}: {e}", "yellow")
            skipped += 1
            continue
        
        # Create entry in Qwen conversation format with relative path
        # Format matches: {"image": "images/001.jpg", "conversations": [{"from": "human", "value": "<image>\ninstruction"}, {"from": "gpt", "value": "answer"}]}
        entry = {
            "image": relative_image_path,
            "conversations": [
                {
                    "from": "human",
                    "value": f"<image>\n{instruction}"
                },
                {
                    "from": "gpt",
                    "value": caption
                }
            ]
        }
        
        samples_data.append(entry)
    
    if skipped > 0:
        cprint(f"Warning: Skipped {skipped} samples without captions", "yellow")
    
    if not samples_data:
        raise SystemExit("ERROR: No valid samples found with captions")
    
    cprint(f"Found {len(samples_data)} valid samples", "green")
    
    # Shuffle and split
    random.seed(seed)
    random.shuffle(samples_data)
    
    split_idx = int(len(samples_data) * train_split)
    train_data = samples_data[:split_idx]
    val_data = samples_data[split_idx:]
    
    cprint(f"Train samples: {len(train_data)}", "blue")
    cprint(f"Val samples: {len(val_data)}", "blue")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Write JSON files (single JSON array format)
    train_path = output_dir / "train.json"
    val_path = output_dir / "val.json"
    
    cprint(f"Writing train data to {train_path}...", "blue")
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    cprint(f"Writing val data to {val_path}...", "blue")
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    
    cprint(f"\n✓ Successfully exported dataset to {output_dir}", "green")
    cprint(f"  Train: {train_path} ({len(train_data)} samples)", "green")
    cprint(f"  Val: {val_path} ({len(val_data)} samples)", "green")
    cprint(f"  Images: {images_dir} ({len(samples_data)} images)", "green")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Export FiftyOne Cosmos dataset to Qwen JSON format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="Cosmos-Synthetic-Base",
        help="Name of the FiftyOne dataset to export",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory for JSON files and images folder (default: <script_dir>/qwen_export)",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Fraction of data to use for training (default: 0.8)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default="Describe the scene and identify any hazards.",
        help="Instruction text to use for all samples",
    )
    
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()
    
    # Set default output directory
    if not args.output_dir:
        script_dir = pathlib.Path(__file__).parent
        args.output_dir = script_dir / "qwen_export"
    
    # Validate train split
    if not 0 < args.train_split < 1:
        raise SystemExit(f"ERROR: train-split must be between 0 and 1, got {args.train_split}")
    
    cprint(f"Exporting dataset '{args.dataset_name}' to Qwen JSON format", "blue")
    cprint(f"Output directory: {args.output_dir}", "blue")
    cprint(f"Train split: {args.train_split}", "blue")
    
    export_dataset_to_json(
        dataset_name=args.dataset_name,
        output_dir=args.output_dir,
        train_split=args.train_split,
        seed=args.seed,
        instruction=args.instruction,
    )
    
    cprint("Done!", "green")


if __name__ == "__main__":
    main()

