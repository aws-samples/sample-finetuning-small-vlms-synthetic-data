#!/usr/bin/env python3
"""
Test Qwen3-VL trained model locally before deployment.

This script loads your trained model from the training output directory
and tests it using the same inference functions from inference_qwen.py.

Usage:
    python code-examples/module_5/test_qwen_local.py \
        --model_dir outputs/qwen2_5_vl_3b_lora \
        --image_path path/to/test/image.jpg \
        --prompt "Describe the driving scene and identify any hazards."
"""

import argparse
from pathlib import Path
from PIL import Image
import torch

# Import inference functions from module 5
import sys
sys.path.insert(0, str(Path(__file__).parent))
from inference_qwen import model_fn, predict_fn


def test_model_local(
    model_dir: str,
    image_path: str,
    prompt: str = "Describe this image.",
    base_model_name: str = None,
):
    """
    Test a trained Qwen3-VL model locally.
    
    Args:
        model_dir: Path to trained model directory (from train_qwen_vl.py output_dir)
        image_path: Path to test image
        prompt: Text prompt for the model
        base_model_name: Optional base model name if LoRA adapter needs base model
    """
    print("=" * 70)
    print("Testing Qwen3-VL Trained Model Locally")
    print("=" * 70)
    print(f"Model directory: {model_dir}")
    print(f"Test image: {image_path}")
    print(f"Prompt: {prompt}")
    print()
    
    # Load model using the same function as SageMaker deployment
    print("Loading model...")
    model = None
    processor = None
    model_type = None
    try:
        result = model_fn(model_dir)
        model, processor = result
        # Get model type if stored
        model_type = getattr(model, '_model_type', 'Qwen-VL')
        print(f"✓ Model loaded successfully ({model_type})")
        print(f"  Model device: {next(model.parameters()).device}")
        print(f"  Model dtype: {next(model.parameters()).dtype}")
        print()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("\nTroubleshooting:")
        print("1. Check that model_dir contains:")
        print("   - adapter_model.safetensors (LoRA weights)")
        print("   - adapter_config.json (LoRA config)")
        print("   - tokenizer files")
        print("   - processor files")
        print("2. If using LoRA, ensure base model can be loaded from HuggingFace")
        print("3. Check GPU availability: nvidia-smi")
        return
    
    # Load test image
    print("Loading test image...")
    try:
        image = Image.open(image_path)
        print(f"✓ Image loaded: {image.size[0]}x{image.size[1]} pixels")
        print()
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return
    
    # Run inference
    print("Running inference...")
    try:
        # Use the predict_fn from inference_qwen.py
        # Matches VIT pattern: predict_fn(input_object, model)
        response = predict_fn(
            input_object={"image": image, "prompt": prompt},
            model=(model, processor)
        )
        
        print("=" * 70)
        print("Model Response:")
        print("=" * 70)
        print(response)
        print("=" * 70)
        print()
        print("✓ Inference successful!")
        
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test with default prompt too
    if prompt != "Describe this image.":
        print("\n" + "=" * 70)
        print("Testing with default prompt...")
        print("=" * 70)
        try:
            # Use same model tuple format (matches VIT pattern)
            default_response = predict_fn(
                input_object=image,
                model=(model, processor)
            )
            print(default_response)
            print("=" * 70)
        except Exception as e:
            print(f"❌ Error: {e}")


def test_batch(model_dir: str, image_dir: str, prompt: str = None):
    """
    Test model on multiple images from a directory.
    
    Args:
        model_dir: Path to trained model directory
        image_dir: Directory containing test images
        prompt: Optional prompt to use for all images
    """
    import glob
    
    print("=" * 70)
    print("Batch Testing Qwen3-VL Model")
    print("=" * 70)
    
    # Load model
    print("Loading model...")
    model, processor = model_fn(model_dir)
    model_type = getattr(model, '_model_type', 'Qwen-VL')
    print(f"✓ Model loaded ({model_type})")
    
    # Find images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(str(Path(image_dir) / ext)))
        image_paths.extend(glob.glob(str(Path(image_dir) / "**" / ext), recursive=True))
    
    if not image_paths:
        print(f"❌ No images found in {image_dir}")
        return
    
    print(f"Found {len(image_paths)} images")
    print()
    
    # Test each image
    results = []
    for i, img_path in enumerate(image_paths, 1):
        print(f"[{i}/{len(image_paths)}] Testing: {Path(img_path).name}")
        try:
            image = Image.open(img_path)
            test_prompt = prompt or "Describe the driving scene and identify any hazards."
            
            # Prepare model tuple (matches VIT pattern)
            response = predict_fn(
                input_object={"image": image, "prompt": test_prompt},
                model=(model, processor)
            )
            
            results.append({
                "image": Path(img_path).name,
                "response": response,
                "status": "success"
            })
            print(f"  ✓ {response[:100]}..." if len(response) > 100 else f"  ✓ {response}")
            print()
            
        except Exception as e:
            results.append({
                "image": Path(img_path).name,
                "error": str(e),
                "status": "error"
            })
            print(f"  ❌ Error: {e}")
            print()
    
    # Summary
    print("=" * 70)
    print("Batch Test Summary")
    print("=" * 70)
    print(f"Total images: {len(image_paths)}")
    print(f"Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"Failed: {sum(1 for r in results if r['status'] == 'error')}")
    print()
    
    # Show failed images
    failed = [r for r in results if r['status'] == 'error']
    if failed:
        print("Failed images:")
        for r in failed:
            print(f"  - {r['image']}: {r.get('error', 'Unknown error')}")


def main():
    parser = argparse.ArgumentParser(
        description="Test Qwen3-VL trained model locally",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="Path to trained model directory (output_dir from train_qwen_vl.py)",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        help="Path to single test image",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        help="Directory containing test images (for batch testing)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Describe the driving scene and identify any hazards.",
        help="Text prompt for the model",
    )
    
    args = parser.parse_args()
    
    if not args.image_path and not args.image_dir:
        parser.error("Either --image_path or --image_dir must be provided")
    
    if args.image_path and args.image_dir:
        parser.error("Provide either --image_path (single) or --image_dir (batch), not both")
    
    # Single image test
    if args.image_path:
        test_model_local(
            model_dir=args.model_dir,
            image_path=args.image_path,
            prompt=args.prompt,
        )
    
    # Batch test
    if args.image_dir:
        test_batch(
            model_dir=args.model_dir,
            image_dir=args.image_dir,
            prompt=args.prompt,
        )


if __name__ == "__main__":
    main()

