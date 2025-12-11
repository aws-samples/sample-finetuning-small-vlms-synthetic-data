#!/usr/bin/env python3
"""
Module 3: Cosmos Drive Dreams - Dataset Downloader

Downloads a small subset of the Cosmos-Drive-Dreams dataset from HuggingFace.
This makes Module 3 fully runnable with zero simulator setup.

Usage:
    python code-examples/module_3/cosmos_dreams_download.py \
        --num-clips 10 \
        --output-dir data/cosmos_dreams/raw \
        --include-lidar

Reference:
    https://github.com/nv-tlabs/Cosmos-Drive-Dreams/tree/main/cosmos-drive-dreams-toolkits
"""

import os
import argparse
from pathlib import Path
from typing import Optional
from tqdm import tqdm
from huggingface_hub import HfApi, HfFileSystem

# Dataset repository on HuggingFace
DATASET_REPO = "nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams"

# Common folders always downloaded
COMMON_FOLDERS = [
    "all_object_info",
    "captions",
    "car_mask_coarse",
    "ftheta_intrinsic",
    "pinhole_intrinsic",
    "pose",
    "vehicle_pose",
]

# Extra folders per data type
EXTRA_FOLDERS = {
    "hdmap": [
        "3d_crosswalks",
        "3d_lanelines",
        "3d_lanes",
        "3d_poles",
        "3d_road_boundaries",
        "3d_road_markings",
        "3d_traffic_lights",
        "3d_traffic_signs",
        "3d_wait_lines",
    ],
    "lidar": ["lidar_raw"],
    "synthetic": ["cosmos_synthetic"],
}


def verify_access(repo: str) -> bool:
    """Verify access to the HuggingFace dataset."""
    try:
        fs = HfFileSystem()
        fs.ls(f"datasets/{repo}")
        return True
    except Exception as e:
        print(f"⚠️  Access verification failed: {e}")
        print(f"   Visit https://huggingface.co/datasets/{repo} to request access")
        return False


def get_clip_basenames(fs: HfFileSystem, repo: str, folders: list, limit: Optional[int] = None) -> set:
    """Get unique clip basenames from the dataset."""
    prefix = f"datasets/{repo}/"
    basenames = set()
    
    # Look in common folders to find clip identifiers
    for folder in folders:
        try:
            files = fs.find(f"{prefix}{folder}", detail=False)
            for file_path in files:
                # Extract basename (clip identifier)
                filename = Path(file_path).name
                basename = filename.rsplit('.', 1)[0] if '.' in filename else filename
                # Remove common suffixes to get clip ID
                basename = basename.split('_')[0] if '_' in basename else basename
                basenames.add(basename)
                
                if limit and len(basenames) >= limit:
                    break
        except Exception as e:
            print(f"⚠️  Warning: Could not list {folder}: {e}")
    
    return basenames


def download_clip_files(
    api: HfApi,
    repo: str,
    basenames: set,
    folders: list,
    output_dir: Path,
    include_lidar: bool = False
) -> int:
    """Download files for specific clip basenames."""
    downloaded = 0
    prefix = f"datasets/{repo}/"
    
    # Determine which folders to download
    folders_to_download = list(COMMON_FOLDERS)
    if include_lidar:
        folders_to_download.extend(EXTRA_FOLDERS.get("lidar", []))
    
    # Find and download matching files
    fs = HfFileSystem()
    all_files = []
    
    for folder in folders_to_download:
        try:
            files = fs.find(f"{prefix}{folder}", detail=False)
            for file_path in files:
                filename = Path(file_path).name
                basename = filename.rsplit('.', 1)[0] if '.' in filename else filename
                clip_id = basename.split('_')[0] if '_' in basename else basename
                
                if clip_id in basenames:
                    rel_path = file_path[len(prefix):]
                    all_files.append(rel_path)
        except Exception as e:
            print(f"⚠️  Warning: Could not process {folder}: {e}")
    
    # Download files
    print(f"📥 Downloading {len(all_files)} files for {len(basenames)} clips...")
    
    for rel_path in tqdm(all_files, desc="Downloading"):
        try:
            local_path = output_dir / rel_path
            local_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Skip if already exists
            if local_path.exists():
                continue
            
            api.hf_hub_download(
                repo_id=repo,
                filename=rel_path,
                repo_type="dataset",
                local_dir=str(output_dir),
                local_dir_use_symlinks=False,
            )
            downloaded += 1
        except Exception as e:
            print(f"❌ Failed to download {rel_path}: {e}")
    
    return downloaded


def validate_download(output_dir: Path) -> dict:
    """Validate the downloaded dataset structure."""
    stats = {
        "clips": 0,
        "images": 0,
        "annotations": 0,
        "lidar": 0,
    }
    
    # Count files in key directories
    if (output_dir / "captions").exists():
        stats["annotations"] = len(list((output_dir / "captions").glob("*")))
    
    if (output_dir / "lidar_raw").exists():
        stats["lidar"] = len(list((output_dir / "lidar_raw").glob("*")))
    
    # Estimate clips from unique basenames in captions
    if (output_dir / "captions").exists():
        basenames = set()
        for file in (output_dir / "captions").glob("*"):
            basename = file.stem.split('_')[0]
            basenames.add(basename)
        stats["clips"] = len(basenames)
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Download Cosmos-Drive-Dreams dataset subset from HuggingFace"
    )
    parser.add_argument(
        "--num-clips",
        type=int,
        default=10,
        help="Number of clips to download (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/cosmos_dreams/raw",
        help="Output directory for downloaded data (default: data/cosmos_dreams/raw)",
    )
    parser.add_argument(
        "--include-lidar",
        action="store_true",
        help="Include LiDAR data (increases download size significantly)",
    )
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Cosmos-Drive-Dreams Dataset Downloader")
    print("=" * 60)
    print(f"Repository: {DATASET_REPO}")
    print(f"Output directory: {output_dir}")
    print(f"Number of clips: {args.num_clips}")
    print(f"Include LiDAR: {args.include_lidar}")
    print()
    
    # Verify access
    if not verify_access(DATASET_REPO):
        print("\n❌ Cannot access dataset. Please request access on HuggingFace.")
        return 1
    
    # Initialize API
    api = HfApi()
    fs = HfFileSystem()
    
    # Get clip identifiers
    print("🔍 Discovering available clips...")
    all_folders = COMMON_FOLDERS.copy()
    if args.include_lidar:
        all_folders.extend(EXTRA_FOLDERS.get("lidar", []))
    
    basenames = get_clip_basenames(fs, DATASET_REPO, all_folders, limit=args.num_clips)
    
    if not basenames:
        print("❌ No clips found. Check your HuggingFace access.")
        return 1
    
    print(f"✓ Found {len(basenames)} unique clips")
    
    # Download files
    downloaded = download_clip_files(
        api, DATASET_REPO, basenames, all_folders, output_dir, args.include_lidar
    )
    
    # Validate
    print("\n📊 Validating download...")
    stats = validate_download(output_dir)
    
    print("\n" + "=" * 60)
    print("Download Summary")
    print("=" * 60)
    print(f"✓ Downloaded {downloaded} files")
    print(f"✓ Clips: {stats['clips']}")
    print(f"✓ Annotations: {stats['annotations']}")
    if args.include_lidar:
        print(f"✓ LiDAR files: {stats['lidar']}")
    print(f"\n📁 Data saved to: {output_dir}")
    print("\n✅ Download complete!")
    print("\nNext steps:")
    print("  1. Review the dataset structure")
    print("  2. Run: python code-examples/module_3/cosmos_dreams_to_fiftyone.py")
    print("  3. Use the converted dataset in Module 4 training")
    
    return 0


if __name__ == "__main__":
    exit(main())


