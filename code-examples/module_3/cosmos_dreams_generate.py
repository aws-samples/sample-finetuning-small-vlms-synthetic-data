#!/usr/bin/env python3
"""
Module 3: Cosmos Drive Dreams - Synthetic Data Generation

Generate synthetic AV data using Cosmos-Transfer 2.5 with depth, segmentation, edge, HDMap, or LiDAR conditioning.
This script wraps the official Cosmos-Transfer 2.5 inference pipeline.

Based on:
    https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-carla-sdg-augmentation/inference.html
    https://docs.nvidia.com/cosmos/latest/transfer2.5/
    https://github.com/nvidia-cosmos/cosmos-transfer2.5

Usage:
    # Generate using depth control (recommended for AV)
    python code-examples/module_3/cosmos_dreams_generate.py \
        --input-video data/cosmos_dreams/raw/input_video.mp4 \
        --control-type depth \
        --control-video data/cosmos_dreams/raw/depth_video.mp4 \
        --cosmos-repo /path/to/cosmos-transfer2.5 \
        --output-dir data/cosmos_dreams/synthetic \
        --prompt "Realistic highway driving scene during daytime"

    # Generate using edge control
    python code-examples/module_3/cosmos_dreams_generate.py \
        --input-video data/cosmos_dreams/raw/input_video.mp4 \
        --control-type edge \
        --control-video data/cosmos_dreams/raw/edge_video.mp4 \
        --cosmos-repo /path/to/cosmos-transfer2.5 \
        --output-dir data/cosmos_dreams/synthetic

Note: Requires Cosmos-Transfer 2.5 installation. See README.md for setup.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def check_cosmos_installation(cosmos_repo_path: Optional[Path] = None) -> bool:
    """Check if Cosmos-Transfer 2.5 is installed and accessible."""
    if cosmos_repo_path:
        cosmos_path = Path(cosmos_repo_path)
    else:
        # Try to find cosmos-transfer2.5 in common locations
        cosmos_path = Path.cwd() / "cosmos-transfer2.5"
        if not cosmos_path.exists():
            cosmos_path = Path.home() / "cosmos-transfer2.5"
    
    if not cosmos_path.exists():
        logger.error(
            f"Cosmos-Transfer 2.5 repository not found at {cosmos_path}.\n"
            "Please clone: git clone git@github.com:nvidia-cosmos/cosmos-transfer2.5.git"
        )
        return False
    
    inference_script = cosmos_path / "examples" / "inference.py"
    if not inference_script.exists():
        logger.error(f"Cosmos-Transfer 2.5 inference script not found at {inference_script}")
        return False
    
    logger.info(f"✓ Found Cosmos-Transfer 2.5 at: {cosmos_path}")
    return True


def create_params_file(
    output_dir: Path,
    input_video: Path,
    control_type: str = "depth",
    control_path: Optional[Path] = None,
    prompt_path: Optional[Path] = None,
    prompt: Optional[str] = None,
    control_weight: float = 1.0,
    params_file_path: Optional[Path] = None,
) -> Path:
    """
    Create params JSON file for Cosmos-Transfer 2.5.
    
    Based on the configuration format from:
    https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-carla-sdg-augmentation/inference.html
    
    Args:
        output_dir: Directory to save the params file and outputs
        control_type: Type of control ('depth', 'seg', 'edge', 'hdmap', 'lidar')
        input_video: Input video file path
        control_path: Path to control video (depth/seg/edge map)
        prompt_path: Optional path to JSON file with prompt/negative_prompt
        prompt: Optional text prompt (if prompt_path not provided)
        control_weight: Control strength (default: 1.0)
        params_file_path: Optional path to existing params file to copy
    
    Returns:
        Path to the params file
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if params_file_path and params_file_path.exists():
        params_path = output_dir / params_file_path.name
        import shutil
        shutil.copy(params_file_path, params_path)
        logger.info(f"✓ Copied params file from: {params_file_path}")
        return params_path
    
    # Create params file following Cosmos Transfer 2.5 format
    # Based on: https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-carla-sdg-augmentation/inference.html
    params = {
        "video_path": str(input_video),
        "output_dir": str(output_dir),
        "control_weight": control_weight,
    }
    
    # Add prompt (either from file or direct string)
    if prompt_path and prompt_path.exists():
        params["prompt_path"] = str(prompt_path)
    elif prompt:
        # Create a simple prompt file if only text provided
        prompt_file = output_dir / "prompt.json"
        prompt_data = {
            "prompt": prompt,
            "negative_prompt": (
                "The video captures a game playing, with bad crappy graphics and cartoonish frames. "
                "It represents a recording of old outdated games. The lighting looks very fake. "
                "The textures are very raw and basic. The geometries are very primitive. "
                "The images are very pixelated and of poor CG quality. There are many subtitles in the footage. "
                "Overall, the video is unrealistic at all."
            )
        }
        with open(prompt_file, 'w') as f:
            json.dump(prompt_data, f, indent=2)
        params["prompt_path"] = str(prompt_file)
        logger.info(f"✓ Created prompt file: {prompt_file}")
    
    # Add control configuration based on type
    # Control types: depth, seg (segmentation), edge, hdmap, lidar
    if control_type == "depth":
        if not control_path:
            raise ValueError("control_path required for depth control")
        params["depth"] = {
            "control_path": str(control_path)
        }
    elif control_type == "seg":
        if not control_path:
            raise ValueError("control_path required for segmentation control")
        params["seg"] = {
            "control_path": str(control_path)
        }
    elif control_type == "edge":
        if not control_path:
            raise ValueError("control_path required for edge control")
        params["edge"] = {
            "control_path": str(control_path)
        }
    elif control_type == "hdmap":
        if not control_path:
            raise ValueError("control_path required for HDMap control")
        params["hdmap"] = {
            "control_path": str(control_path)
        }
    elif control_type == "lidar":
        if not control_path:
            raise ValueError("control_path required for LiDAR control")
        params["lidar"] = {
            "control_path": str(control_path)
        }
    else:
        raise ValueError(f"Unknown control_type: {control_type}. Use 'depth', 'seg', 'edge', 'hdmap', or 'lidar'")
    
    params_path = output_dir / f"cosmos_av_{control_type}_params.json"
    with open(params_path, 'w') as f:
        json.dump(params, f, indent=2)
    
    logger.info(f"✓ Created params file: {params_path}")
    return params_path


def find_control_video(
    input_dir: Path,
    control_type: str,
) -> Optional[Path]:
    """
    Find control video file (depth, segmentation, edge) in input directory.
    
    For Cosmos Transfer 2.5, control videos are typically:
    - Depth: depth maps as video
    - Segmentation: segmentation masks as video
    - Edge: edge detection maps as video
    - HDMap: HDMap visualizations as video
    - LiDAR: LiDAR point cloud visualizations as video
    """
    # Look for control video files
    video_extensions = ['.mp4', '.avi', '.mov']
    
    # Try common naming patterns
    patterns = [
        f"*{control_type}*",
        f"*control*",
        f"*{control_type}_control*",
    ]
    
    for pattern in patterns:
        for ext in video_extensions:
            matches = list(input_dir.glob(f"{pattern}{ext}"))
            if matches:
                logger.info(f"✓ Found {control_type} control video: {matches[0]}")
                return matches[0]
    
    # If no specific control video found, look for any video
    for ext in video_extensions:
        videos = list(input_dir.glob(f"*{ext}"))
        if videos:
            logger.warning(
                f"Using generic video as control: {videos[0]}\n"
                f"Consider providing a specific {control_type} control video for better results."
            )
            return videos[0]
    
    return None


def generate_with_cosmos_transfer25(
    cosmos_repo_path: Path,
    params_file: Path,
    output_dir: Path,
    num_gpus: int = 1,
) -> bool:
    """
    Run Cosmos-Transfer 2.5 inference using the official inference script.
    
    Based on:
    https://docs.nvidia.com/cosmos/latest/transfer2.5/quickstart_guide.html
    """
    logger.info("=" * 60)
    logger.info("Running Cosmos-Transfer 2.5 Inference")
    logger.info("=" * 60)
    
    # Change to cosmos-transfer2.5 directory
    original_cwd = Path.cwd()
    os.chdir(cosmos_repo_path)
    
    try:
        # Prepare inference script path
        inference_script = cosmos_repo_path / "examples" / "inference.py"
        
        if not inference_script.exists():
            logger.error(f"Inference script not found: {inference_script}")
            return False
        
        if not params_file.exists():
            logger.error(f"Params file not found: {params_file}")
            return False
        
        # Prepare output paths
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Build command - Cosmos-Transfer 2.5 uses params_file approach
        if num_gpus == 1:
            # Single GPU inference
            cmd = [
                sys.executable,
                str(inference_script),
                "--params_file", str(params_file),
            ]
        else:
            # Multi-GPU inference
            cmd = [
                sys.executable, "-m", "torchrun",
                "--nproc_per_node", str(num_gpus),
                "--master_port", "12341",
                "-m", "examples.inference",
                "--params_file", str(params_file),
                "--num_gpus", str(num_gpus),
            ]
        
        # Set environment variables
        env = os.environ.copy()
        env["PYTHONPATH"] = str(cosmos_repo_path)
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        
        logger.info(f"Running command: {' '.join(cmd)}")
        logger.info(f"Working directory: {cosmos_repo_path}")
        logger.info(f"Params file: {params_file}")
        logger.info(f"Output directory: {output_dir}")
        logger.info()
        
        # Run inference
        result = subprocess.run(
            cmd,
            cwd=cosmos_repo_path,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        
        if result.returncode == 0:
            logger.info("✅ Cosmos-Transfer 2.5 inference completed successfully!")
            logger.info(f"📁 Check output in: {output_dir}")
            return True
        else:
            logger.error("❌ Cosmos-Transfer 2.5 inference failed!")
            logger.error(f"Return code: {result.returncode}")
            logger.error(f"STDOUT:\n{result.stdout}")
            logger.error(f"STDERR:\n{result.stderr}")
            return False
            
    except Exception as e:
        logger.error(f"Error running Cosmos-Transfer 2.5: {e}", exc_info=True)
        return False
    finally:
        os.chdir(original_cwd)


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic AV data using Cosmos-Transfer 2.5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate using depth control (recommended for AV)
  python cosmos_dreams_generate.py \\
      --input-video data/cosmos_dreams/raw/input_video.mp4 \\
      --control-type depth \\
      --control-video data/cosmos_dreams/raw/depth_video.mp4 \\
      --cosmos-repo /path/to/cosmos-transfer2.5 \\
      --prompt "Realistic highway driving scene during daytime"

  # Generate using edge control
  python cosmos_dreams_generate.py \\
      --input-video data/cosmos_dreams/raw/input_video.mp4 \\
      --control-type edge \\
      --control-video data/cosmos_dreams/raw/edge_video.mp4 \\
      --cosmos-repo /path/to/cosmos-transfer2.5 \\
      --prompt "Urban driving scene with clear weather"

  # Generate using HDMap control
  python cosmos_dreams_generate.py \\
      --input-video data/cosmos_dreams/raw/input_video.mp4 \\
      --control-type hdmap \\
      --control-video data/cosmos_dreams/raw/hdmap_video.mp4 \\
      --cosmos-repo /path/to/cosmos-transfer2.5

Based on: https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-carla-sdg-augmentation/inference.html
        """
    )
    
    # Required inputs
    parser.add_argument(
        "--input-video",
        type=str,
        required=True,
        help="Input video file path (required)",
    )
    parser.add_argument(
        "--control-type",
        type=str,
        choices=["depth", "seg", "edge", "hdmap", "lidar"],
        default="depth",
        help="Type of control to use: depth, seg (segmentation), edge, hdmap, or lidar (default: depth)",
    )
    parser.add_argument(
        "--control-video",
        type=str,
        help="Control video file path (depth/seg/edge map video). If not provided, will search in input directory.",
    )
    
    # Cosmos-Transfer 2.5 setup
    parser.add_argument(
        "--cosmos-repo",
        type=str,
        help="Path to cosmos-transfer2.5 repository (default: ./cosmos-transfer2.5 or ~/cosmos-transfer2.5)",
    )
    parser.add_argument(
        "--params-file",
        type=str,
        help="Path to existing params JSON file (optional - will create one if not provided)",
    )
    
    # Generation parameters
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/cosmos_dreams/synthetic",
        help="Output directory for generated data",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        help="Text prompt describing the scene. If not provided, uses default AV prompt.",
    )
    parser.add_argument(
        "--prompt-file",
        type=str,
        help="Path to JSON file with prompt and negative_prompt (optional)",
    )
    parser.add_argument(
        "--control-weight",
        type=float,
        default=1.0,
        help="Control strength (default: 1.0)",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs to use (default: 1)",
    )
    
    args = parser.parse_args()
    
    # Validate input video
    input_video = Path(args.input_video)
    if not input_video.exists():
        logger.error(f"Input video not found: {input_video}")
        return 1
    
    # Find or check Cosmos-Transfer 2.5 repository
    if args.cosmos_repo:
        cosmos_repo = Path(args.cosmos_repo)
    else:
        cosmos_repo = Path.cwd() / "cosmos-transfer2.5"
        if not cosmos_repo.exists():
            cosmos_repo = Path.home() / "cosmos-transfer2.5"
    
    if not check_cosmos_installation(cosmos_repo):
        return 1
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find control video
    control_video = None
    if args.control_video:
        control_video = Path(args.control_video)
        if not control_video.exists():
            logger.error(f"Control video not found: {control_video}")
            return 1
    else:
        # Try to find control video in input video's directory
        input_dir = input_video.parent
        control_video = find_control_video(input_dir, args.control_type)
        if not control_video:
            logger.error(
                f"Control video not found for {args.control_type} control.\n"
                f"Please provide --control-video or ensure control video exists in {input_dir}"
            )
            return 1
    
    # Default prompt for AV scenes if not provided
    if not args.prompt and not args.prompt_file:
        args.prompt = (
            "The video is captured from a camera mounted on a car. The camera is facing forward. "
            "The video captures a realistic driving scene on a multi-lane road during the day. "
            "The sky is clear and the weather conditions are good. The road is well-maintained "
            "with clear lane markings and proper signage."
        )
    
    # Create params file
    params_file_path = None
    if args.params_file:
        params_file_path = Path(args.params_file)
        if not params_file_path.exists():
            logger.error(f"Params file not found: {params_file_path}")
            return 1
    
    prompt_path = None
    if args.prompt_file:
        prompt_path = Path(args.prompt_file)
        if not prompt_path.exists():
            logger.error(f"Prompt file not found: {prompt_path}")
            return 1
    
    params_file = create_params_file(
        output_dir=output_dir,
        control_type=args.control_type,
        input_video=input_video,
        control_path=control_video,
        prompt_path=prompt_path,
        prompt=args.prompt,
        control_weight=args.control_weight,
        params_file_path=params_file_path,
    )
    
    # Run generation
    success = generate_with_cosmos_transfer25(
        cosmos_repo_path=cosmos_repo,
        params_file=params_file,
        output_dir=output_dir,
        num_gpus=args.num_gpus,
    )
    
    if success:
        logger.info("\n✅ Generation complete!")
        logger.info(f"📁 Check output in: {output_dir}")
        logger.info("\nNext steps:")
        logger.info("  1. Review generated videos")
        logger.info("  2. Convert to FiftyOne format")
        logger.info("  3. Use in Module 4 training")
        return 0
    else:
        logger.error("\n❌ Generation failed. Check logs above for details.")
        return 1


if __name__ == "__main__":
    exit(main())
