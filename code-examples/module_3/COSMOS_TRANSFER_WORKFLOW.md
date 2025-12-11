# Cosmos Transfer 2.5 Generation Workflow

## Overview

This document explains how `cosmos_dreams_generate.py` works and the overall plan for using Cosmos Transfer 2.5 in Module 3.

## The Big Picture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Cosmos Transfer 2.5 Pipeline                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Download Real Data                                         │
│     ↓                                                           │
│     Cosmos-Drive-Dreams dataset (HuggingFace)                  │
│     - RGB videos                                               │
│     - HDMap data                                               │
│     - LiDAR point clouds                                       │
│                                                                 │
│  2. Prepare Control Videos                                      │
│     ↓                                                           │
│     Extract/Generate control modalities:                       │
│     - Depth maps (from RGB or LiDAR)                          │
│     - Segmentation masks                                       │
│     - Edge detection maps                                      │
│     - HDMap visualizations                                     │
│                                                                 │
│  3. Generate Synthetic Variations                               │
│     ↓                                                           │
│     Cosmos Transfer 2.5                                        │
│     Input:  Original video + Control video + Prompt            │
│     Output: Photorealistic augmented video                     │
│                                                                 │
│  4. Convert & Train                                            │
│     ↓                                                           │
│     FiftyOne → COCO format → Module 4 Training                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## How the Code Works

### Step-by-Step Execution Flow

#### 1. **Validation Phase** (`main()` function)

```python
# User provides:
--input-video: Original video (required)
--control-type: depth/seg/edge/hdmap/lidar (default: depth)
--control-video: Control video path (optional - auto-searches)
--cosmos-repo: Path to cosmos-transfer2.5 (auto-detects if not provided)
--prompt: Text description of desired output
```

**What happens:**
- ✅ Validates input video exists
- ✅ Checks Cosmos-Transfer 2.5 installation
- ✅ Finds or validates control video
- ✅ Sets default prompt if not provided

#### 2. **Params File Creation** (`create_params_file()`)

This is the **key configuration step**. The script creates a JSON params file that Cosmos Transfer 2.5 uses for inference.

**Example params file structure:**
```json
{
  "video_path": "data/cosmos_dreams/raw/input_video.mp4",
  "output_dir": "data/cosmos_dreams/synthetic",
  "control_weight": 1.0,
  "prompt_path": "outputs/prompt.json",
  "depth": {
    "control_path": "data/cosmos_dreams/raw/depth_video.mp4"
  }
}
```

**What the function does:**
1. Creates prompt JSON file (if not provided):
   ```json
   {
     "prompt": "Realistic highway driving scene...",
     "negative_prompt": "The video captures a game playing, with bad crappy graphics..."
   }
   ```
2. Adds control configuration based on `--control-type`:
   - `depth` → `{"depth": {"control_path": "..."}}`
   - `seg` → `{"seg": {"control_path": "..."}}`
   - `edge` → `{"edge": {"control_path": "..."}}`
   - `hdmap` → `{"hdmap": {"control_path": "..."}}`
   - `lidar` → `{"lidar": {"control_path": "..."}}`

#### 3. **Control Video Discovery** (`find_control_video()`)

If user doesn't provide `--control-video`, the script searches for it:

**Search patterns:**
- `*depth*.mp4` (for depth control)
- `*control*.mp4` (generic)
- `*depth_control*.mp4` (specific)

**Fallback:** Uses any video found in the directory (with warning)

#### 4. **Cosmos Transfer 2.5 Execution** (`generate_with_cosmos_transfer25()`)

This function **wraps the official Cosmos Transfer 2.5 inference script**.

**Command structure:**

**Single GPU:**
```bash
python examples/inference.py --params_file path/to/params.json
```

**Multi-GPU:**
```bash
torchrun --nproc_per_node=8 --master_port=12341 \
    -m examples.inference \
    --params_file path/to/params.json \
    --num_gpus 8
```

**What happens:**
1. Changes to cosmos-transfer2.5 directory
2. Sets environment variables (`PYTHONPATH`, `CUDA_VISIBLE_DEVICES`)
3. Runs the official inference script
4. Captures output and logs
5. Returns success/failure

## Control Types Explained

Based on the [Cosmos Cookbook example](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-carla-sdg-augmentation/inference.html):

### 1. **Depth Control** (Recommended for AV)
- **Best for:** Maintaining 3D spatial consistency, realistic occlusions
- **Use cases:** Night scenes, fog, depth-based effects
- **Input:** Depth map video (grayscale, where brightness = distance)

### 2. **Segmentation Control**
- **Best for:** Preserving semantic boundaries, object-specific transformations
- **Use cases:** Weather changes, object-level modifications
- **Input:** Segmentation mask video (colored masks per object class)

### 3. **Edge Control**
- **Best for:** Retaining structural details, geometric precision
- **Use cases:** Snow, rain, maintaining road boundaries
- **Input:** Edge detection video (Canny edges, line drawings)

### 4. **HDMap Control** (AV-specific)
- **Best for:** Lane-level augmentation, road structure preservation
- **Use cases:** Highway scenes, intersection scenarios
- **Input:** HDMap visualization video (lane lines, road boundaries)

### 5. **LiDAR Control** (AV-specific)
- **Best for:** 3D geometry preservation, point cloud conditioning
- **Use cases:** Complex 3D scenes, spatial accuracy
- **Input:** LiDAR visualization video (point cloud renderings)

## Complete Workflow Example

### Scenario: Generate Night Augmentation from Daytime Video

```bash
# Step 1: Download data (already done)
# data/cosmos_dreams/raw/
#   ├── input_video.mp4          # Original daytime video
#   ├── depth_video.mp4          # Depth maps (extracted/generated)
#   └── ...

# Step 2: Generate night variation
python code-examples/module_3/cosmos_dreams_generate.py \
    --input-video data/cosmos_dreams/raw/input_video.mp4 \
    --control-type depth \
    --control-video data/cosmos_dreams/raw/depth_video.mp4 \
    --cosmos-repo ~/cosmos-transfer2.5 \
    --output-dir data/cosmos_dreams/synthetic/night \
    --prompt "The video is captured from a camera mounted on a car. \
              The scene shows a nighttime driving scene with street lamps \
              illuminating the road. Vehicle headlights are visible. \
              The sky is dark with stars visible."

# Step 3: What happens internally
#   1. Validates inputs ✓
#   2. Creates params file:
#      {
#        "video_path": "data/cosmos_dreams/raw/input_video.mp4",
#        "output_dir": "data/cosmos_dreams/synthetic/night",
#        "control_weight": 1.0,
#        "prompt_path": "data/cosmos_dreams/synthetic/night/prompt.json",
#        "depth": {
#          "control_path": "data/cosmos_dreams/raw/depth_video.mp4"
#        }
#      }
#   3. Runs: python examples/inference.py --params_file ...
#   4. Cosmos Transfer 2.5 generates photorealistic night video
#   5. Output saved to: data/cosmos_dreams/synthetic/night/

# Step 4: Convert to FiftyOne
python code-examples/module_3/cosmos_dreams_to_fiftyone.py \
    --input-dir data/cosmos_dreams/synthetic/night \
    --dataset-name cosmos_synthetic_night

# Step 5: Train in Module 4
python code-examples/module_4/train.py \
    --data_dir data/cosmos_dreams/coco_format
```

## Key Design Decisions

### 1. **Wrapper Approach**
- We **don't reimplement** Cosmos Transfer 2.5
- We **wrap** the official `examples/inference.py` script
- This ensures compatibility with official updates

### 2. **Params File Generation**
- Automatically creates params files in the correct format
- Users can also provide their own params files
- Matches the [Cosmos Cookbook format](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-carla-sdg-augmentation/inference.html)

### 3. **Control Video Discovery**
- Auto-searches for control videos if not provided
- Reduces user friction
- Warns if using generic video instead of specific control

### 4. **Prompt Management**
- Creates prompt JSON files automatically
- Includes negative prompt (from cookbook example)
- Supports custom prompt files

## Integration with Module 3 Workflow

```
Module 3 Complete Flow:
┌─────────────────────────────────────────────────────────────┐
│ Step 1: Download                                            │
│   cosmos_dreams_download.py                                 │
│   → Downloads real AV data from HuggingFace                 │
└─────────────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 2: Generate Control Videos (Optional)                  │
│   - Extract depth from RGB                                   │
│   - Generate segmentation masks                              │
│   - Create edge detection maps                               │
│   - Visualize HDMap/LiDAR                                    │
└─────────────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 3: Generate Synthetic Variations                        │
│   cosmos_dreams_generate.py                                 │
│   → Uses Cosmos Transfer 2.5 to create photorealistic       │
│      variations (night, fog, snow, etc.)                    │
└─────────────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 4: Convert to FiftyOne                                  │
│   cosmos_dreams_to_fiftyone.py                              │
│   → Visualize, curate, export to COCO                       │
└─────────────────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 5: Train (Module 4)                                     │
│   train.py                                                   │
│   → Fine-tune VLM on augmented dataset                      │
└─────────────────────────────────────────────────────────────┘
```

## Benefits of This Approach

1. **Zero Simulator Setup**: Download works immediately
2. **Flexible Control**: Choose depth/seg/edge based on use case
3. **Photorealistic Output**: Cosmos Transfer 2.5 produces production-quality videos
4. **Preserves Ground Truth**: Anomaly behaviors maintained (from cookbook)
5. **Scalable**: Generate 18+ variations from single input (cookbook example)

## Prerequisites

1. **Cosmos Transfer 2.5 Installation**:
   ```bash
   git clone git@github.com:nvidia-cosmos/cosmos-transfer2.5.git
   cd cosmos-transfer2.5
   curl -LsSf https://astral.sh/uv/install.sh | sh
   uv sync
   source .venv/bin/activate
   ```

2. **HuggingFace Access**:
   - Login: `hf auth login`
   - Accept NVIDIA Open Model License

3. **GPU Instance** (for generation):
   - Recommended: `p5.4xlarge` (1x H100, $7.60/hr)
   - Budget: `g5.12xlarge` (A10G, $7.88/hr)
   - Minimum: `g4dn.xlarge` (T4, $0.50/hr)

## References

- **Cosmos Cookbook Example**: https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-carla-sdg-augmentation/inference.html
- **Cosmos Transfer 2.5 Docs**: https://docs.nvidia.com/cosmos/latest/transfer2.5/
- **Repository**: https://github.com/nvidia-cosmos/cosmos-transfer2.5

