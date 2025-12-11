#!/usr/bin/env python3
"""
Run Qwen3-VL inference on FiftyOne Cosmos-Synthetic-Base dataset.

This script loads the Cosmos-Synthetic-Base dataset and runs inference
on each sample using the trained model with a default prompt.

Usage:
    python code-examples/module_5/inference_on_fiftyone.py \
        --model_dir outputs/qwen2_5_vl_3b_lora \
        --dataset-name Cosmos-Synthetic-Base \
        --output-field predictions \
        --default-prompt "Describe the driving scene and identify any hazards."
"""

import argparse
import sys
from pathlib import Path
from tqdm import tqdm
from termcolor import cprint

# Add module 5 to path for inference functions
sys.path.insert(0, str(Path(__file__).parent))
from inference_qwen import model_fn, predict_fn

try:
    import fiftyone as fo
except ImportError:
    print("❌ FiftyOne not installed. Install with: pip install fiftyone")
    sys.exit(1)


def run_inference_on_dataset(
    model_dir: str,
    dataset_name: str = "Cosmos-Synthetic-Base",
    default_prompt: str = "Describe the driving scene and identify any hazards.",
    output_field: str = "qwen_predictions",
    batch_size: int = 1,
    limit: int = None,
):
    """
    Run inference on all samples in a FiftyOne dataset.
    
    Args:
        model_dir: Path to trained model directory
        dataset_name: Name of the FiftyOne dataset
        default_prompt: Prompt to use for all samples
        output_field: Field name to store predictions in dataset
        batch_size: Number of samples to process at a time (currently 1)
        limit: Maximum number of samples to process (None = all)
    """
    cprint("=" * 70, "blue")
    cprint("Qwen3-VL Inference on FiftyOne Dataset", "blue")
    cprint("=" * 70, "blue")
    print(f"Dataset: {dataset_name}")
    print(f"Model directory: {model_dir}")
    print(f"Default prompt: {default_prompt}")
    print(f"Output field: {output_field}")
    print()
    
    # Load dataset
    try:
        dataset = fo.load_dataset(dataset_name)
        cprint(f"✓ Loaded dataset with {len(dataset)} samples", "green")
    except Exception as e:
        cprint(f"❌ Error loading dataset '{dataset_name}': {e}", "red")
        return
    
    # Load model
    cprint("Loading model...", "blue")
    try:
        model, processor = model_fn(model_dir)
        model_type = getattr(model, '_model_type', 'Qwen-VL')
        cprint(f"✓ Model loaded successfully ({model_type})", "green")
        cprint(f"  Device: {next(model.parameters()).device}", "blue")
        cprint(f"  Dtype: {next(model.parameters()).dtype}", "blue")
        print()
    except Exception as e:
        cprint(f"❌ Error loading model: {e}", "red")
        import traceback
        traceback.print_exc()
        return
    
    # Check if output field exists, create it if needed
    schema = dataset.get_field_schema()
    if output_field not in schema:
        dataset.add_sample_field(output_field, fo.StringField)
        cprint(f"✓ Added field '{output_field}' to dataset", "green")
    
    # Get samples to process
    samples_to_process = dataset.limit(limit) if limit else dataset
    total_samples = len(samples_to_process)
    
    cprint(f"Processing {total_samples} samples...", "blue")
    print()
    
    # Process samples
    success_count = 0
    error_count = 0
    
    for sample in tqdm(samples_to_process, desc="Running inference"):
        try:
            # Get image filepath
            if not sample.filepath:
                cprint(f"⚠ Warning: Sample {sample.id} has no filepath, skipping", "yellow")
                error_count += 1
                continue
            
            # Load image
            from PIL import Image
            try:
                image = Image.open(sample.filepath)
            except Exception as e:
                cprint(f"⚠ Warning: Could not load image {sample.filepath}: {e}", "yellow")
                error_count += 1
                continue
            
            # Run inference
            # Use dict format to pass image and prompt
            response = predict_fn(
                input_object={"image": image, "prompt": default_prompt},
                model=(model, processor)
            )
            
            # Save prediction to dataset
            sample[output_field] = response
            sample.save()
            
            success_count += 1
            
        except Exception as e:
            cprint(f"❌ Error processing sample {sample.id}: {e}", "red")
            error_count += 1
            # Continue with next sample
    
    # Summary
    print()
    cprint("=" * 70, "blue")
    cprint("Inference Complete", "blue")
    cprint("=" * 70, "blue")
    cprint(f"Total samples: {total_samples}", "green")
    cprint(f"Successful: {success_count}", "green")
    cprint(f"Errors: {error_count}", "red" if error_count > 0 else "green")
    print()
    cprint(f"✓ Predictions saved to field '{output_field}'", "green")
    cprint(f"✓ Dataset saved: {dataset_name}", "green")
    print()
    cprint("To view results:", "blue")
    cprint(f"  session = fo.launch_app(fo.load_dataset('{dataset_name}'))", "cyan")


def export_predictions_to_json(
    dataset_name: str,
    output_field: str,
    output_file: str,
):
    """
    Export predictions from dataset to JSON file.
    
    Args:
        dataset_name: Name of the FiftyOne dataset
        output_field: Field name containing predictions
        output_file: Output JSON file path
    """
    import json
    
    dataset = fo.load_dataset(dataset_name)
    
    predictions = []
    for sample in dataset:
        if output_field in sample and sample[output_field]:
            predictions.append({
                "sample_id": sample.id,
                "filepath": sample.filepath,
                "prediction": sample[output_field],
            })
    
    with open(output_file, 'w') as f:
        json.dump(predictions, f, indent=2)
    
    cprint(f"✓ Exported {len(predictions)} predictions to {output_file}", "green")


def main():
    parser = argparse.ArgumentParser(
        description="Run Qwen3-VL inference on FiftyOne dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="Path to trained model directory (output_dir from train_qwen_vl.py)",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="Cosmos-Synthetic-Base",
        help="Name of the FiftyOne dataset",
    )
    parser.add_argument(
        "--default-prompt",
        type=str,
        default="Describe the driving scene and identify any hazards.",
        help="Default prompt to use for all samples",
    )
    parser.add_argument(
        "--output-field",
        type=str,
        default="qwen_predictions",
        help="Field name to store predictions in dataset",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of samples to process (None = all)",
    )
    parser.add_argument(
        "--export-json",
        type=str,
        default=None,
        help="Export predictions to JSON file (optional)",
    )
    
    args = parser.parse_args()
    
    # Run inference
    run_inference_on_dataset(
        model_dir=args.model_dir,
        dataset_name=args.dataset_name,
        default_prompt=args.default_prompt,
        output_field=args.output_field,
        limit=args.limit,
    )
    
    # Export to JSON if requested
    if args.export_json:
        export_predictions_to_json(
            dataset_name=args.dataset_name,
            output_field=args.output_field,
            output_file=args.export_json,
        )


if __name__ == "__main__":
    main()

