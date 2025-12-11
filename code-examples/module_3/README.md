# Module 3: Cosmos Drive Dreams Synthetic Data

## Overview

This module introduces **NVIDIA Cosmos-Drive-Dreams**, a real-world autonomous vehicle dataset and synthetic data generation pipeline. Unlike generic synthetic data tools, Cosmos-Drive-Dreams is specifically designed for AV applications with multimodal conditioning (HDMap, LiDAR) and realistic world-to-world transfer.

**Time:** 30-45 minutes  
**Cost:** $0 (download only) or $2-5/hour (if generating synthetic data)

---

## Section A: What is Cosmos Drive Dreams?

### Overview

**Cosmos-Drive-Dreams** is a comprehensive dataset and toolkit for autonomous vehicle development that combines:

1. **Real-world driving data** from NVIDIA's fleet
2. **Synthetic data generation** using Cosmos-Transfer 2.5 models
3. **Multimodal conditioning** (HDMap, LiDAR, segmentation, depth)
4. **Rare event augmentation** for safety-critical scenarios

### Key Components

```
┌─────────────────────────────────────────────────────────┐
│              Cosmos-Drive-Dreams Pipeline              │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Real Data → Depth/Seg/Edge/HDMap/LiDAR → Cosmos-Transfer 2.5 → Synthetic│
│     ↓              ↓              ↓              ↓      │
│  Captions    Conditioning    Video Diffusion   Realistic│
│  Objects     Maps/Point      Model            Scenes    │
│  Metadata    Clouds          (7B params)                │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### Dataset Structure

The Cosmos-Drive-Dreams dataset includes:

- **RGB Images**: Real-world driving scenes
- **HDMap Data**: 3D lane lines, crosswalks, traffic signs, road boundaries
- **LiDAR Point Clouds**: 3D spatial information
- **Object Annotations**: Bounding boxes, labels, metadata
- **Captions**: Natural language descriptions
- **Pose Data**: Vehicle and camera poses
- **Synthetic Variants**: Generated realistic variations

### References

- **Dataset Repository**: [nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams)
- **Toolkit**: [Cosmos-Drive-Dreams Toolkits](https://github.com/nv-tlabs/Cosmos-Drive-Dreams/tree/main/cosmos-drive-dreams-toolkits)
- **Generation Model**: [Cosmos-Transfer 2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5)

---

## Section B: How to Download Data

### Quick Start

Download a small subset of the dataset (5-20 clips) for testing:

```bash
python code-examples/module_3/cosmos_dreams_download.py \
    --num-clips 10 \
    --output-dir data/cosmos_dreams/raw
```

### Options

**Download RGB + LiDAR:**
```bash
python code-examples/module_3/cosmos_dreams_download.py \
    --num-clips 10 \
    --output-dir data/cosmos_dreams/raw \
    --include-lidar
```

**Download more clips:**
```bash
python code-examples/module_3/cosmos_dreams_download.py \
    --num-clips 20 \
    --output-dir data/cosmos_dreams/raw
```

### Prerequisites

1. **HuggingFace Access**: Request access to the dataset:
   - Visit: https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams
   - Click "Request Access"
   - Wait for approval (usually within 24 hours)

2. **Install Dependencies**:
   ```bash
   pip install huggingface_hub tqdm
   ```

3. **Authenticate** (if needed):
   ```bash
   huggingface-cli login
   ```

### Dataset Structure After Download

```
data/cosmos_dreams/raw/
├── captions/              # Natural language descriptions
├── all_object_info/      # Bounding boxes, labels
├── car_mask_coarse/      # Vehicle masks
├── lidar_raw/            # LiDAR point clouds (if included)
├── 3d_lanelines/         # HDMap lane line data
├── 3d_crosswalks/        # HDMap crosswalk data
├── 3d_traffic_signs/     # HDMap traffic sign data
├── pose/                 # Camera poses
└── vehicle_pose/         # Vehicle poses
```

### Validation

After downloading, validate the dataset:

```bash
# Check structure
ls -la data/cosmos_dreams/raw/

# Count files
find data/cosmos_dreams/raw -type f | wc -l
```

---

## Section C: How Cosmos Generation Works

### Overview

**Cosmos-Transfer 2.5** is a world-to-world transfer model that generates realistic video from multimodal conditional inputs. It bridges the gap between simulated and real-world environments.

### Key Concepts

#### 1. Multimodal Conditioning

Cosmos-Transfer 2.5 accepts multiple input modalities:

- **HDMap**: Lane lines, crosswalks, traffic signs, road boundaries
- **LiDAR**: 3D point cloud data
- **Segmentation**: Semantic segmentation masks
- **Depth**: Depth maps
- **Edge**: Canny edge detection
- **Text Prompts**: Natural language descriptions

#### 2. Adaptive Spatiotemporal Control

The model uses an **adaptive spatiotemporal control map** to control the strength of each modality across space and time:

```python
# Conceptual example (not actual API)
condition = {
    'hdmap': hdmap_data,      # Spatial structure
    'lidar': lidar_data,      # 3D geometry
    'control_map': control,   # Spatiotemporal weights
    'text_prompt': "Realistic urban driving scene"
}

generated_video = model.generate(condition)
```

#### 3. Video Diffusion Model

Cosmos-Transfer 2.5 uses a **video diffusion model** that:
- Generates temporally consistent video frames
- Maintains spatial coherence across frames
- Handles rare events and edge cases
- Produces photorealistic outputs

### Generation Workflow

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   HDMap     │     │    LiDAR     │     │  Text Prompt │
│   Data      │────▶│   Point      │────▶│   (Optional) │
└──────────────┘     └──────────────┘     └──────────────┘
       │                    │                     │
       └────────────────────┼─────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │  Cosmos-Transfer 2.5   │
              │  (Multimodal Condition) │
              └────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Generated Video      │
              │   (Realistic RGB)      │
              └────────────────────────┘
```

### Example: Generate from HDMap

```bash
python code-examples/module_3/cosmos_dreams_generate.py \
    --hdmap-dir data/cosmos_dreams/raw/3d_lanelines \
    --cosmos-repo /path/to/cosmos-transfer2.5 \
    --output-dir data/cosmos_dreams/synthetic \
    --prompt "Realistic highway driving scene with clear weather" \
    --num-steps 30 \
    --guidance 3.0
```

### Example: Generate from LiDAR

```bash
python code-examples/module_3/cosmos_dreams_generate.py \
    --lidar-dir data/cosmos_dreams/raw/lidar_raw \
    --cosmos-repo /path/to/cosmos-transfer2.5 \
    --input-video data/cosmos_dreams/raw/input_video.mp4 \
    --output-dir data/cosmos_dreams/synthetic \
    --prompt "Urban driving scene with moderate traffic"
```

**Prerequisites:**
1. **Install Cosmos-Transfer 2.5**: 
   ```bash
   # Clone the repository
   git clone git@github.com:nvidia-cosmos/cosmos-transfer2.5.git
   cd cosmos-transfer2.5
   
   # Install git-lfs (required)
   sudo apt install git-lfs
   git lfs install
   
   # Install system dependencies
   sudo apt install curl ffmpeg tree wget
   
   # Install uv (package manager)
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source $HOME/.local/bin/env
   
   # Install dependencies with CUDA 12.8 support
   uv sync --extra=cu128
   source .venv/bin/activate
   ```
   
   For detailed installation instructions, see:
   - [SETUP_GUIDE.md](SETUP_GUIDE.md) - Complete setup walkthrough
   - [Official Setup Guide](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/setup.md)
   - [Cosmos Transfer 2.5 Installation Guide](https://docs.nvidia.com/cosmos/latest/transfer2.5/installation.html)

2. **HuggingFace Authentication**:
   ```bash
   # Install HuggingFace CLI
   uv tool install -U "huggingface_hub[cli]"
   
   # Login with your access token
   hf auth login
   ```
   
   **Important**: 
   - Generate a HuggingFace access token with **Read** permissions
   - Accept the [NVIDIA Open Model License Agreement](https://huggingface.co/collections/nvidia/cosmos-transfer1-67c9d328196453be6e568d3e)
   - Checkpoints will be automatically downloaded during inference (no manual download needed)

3. **GPU Instance Setup** (if running on EC2):
   - See [Module 3 documentation](../modules/module-3-synthetic-data-generation.md) for EC2 setup
   - Recommended: `p5.4xlarge` (H100, $7.60/hr) or `g5.12xlarge` (A10G, $7.88/hr)

4. **Prepare Input Data**:
   - Input video: Original video from Cosmos-Drive-Dreams dataset
   - Control video: Depth/segmentation/edge maps (extracted or generated)
   - See [COSMOS_TRANSFER_WORKFLOW.md](COSMOS_TRANSFER_WORKFLOW.md) for details

**Note**: Full generation requires Cosmos-Transfer 2.5 setup. Checkpoints are downloaded automatically during first inference. See [official documentation](https://docs.nvidia.com/cosmos/latest/transfer2.5/) for detailed usage.

### Rare Event Augmentation

One key advantage of Cosmos-Drive-Dreams is **rare event augmentation**:

- Generate variations of safety-critical scenarios
- Increase dataset diversity without collecting more real data
- Control specific conditions (weather, lighting, traffic density)

### Model Variants

### Model Variants

Cosmos-Transfer 2.5 supports multiple control types:
- **Depth Control**: Best for 3D spatial consistency (recommended for AV)
- **Segmentation Control**: Preserves semantic boundaries
- **Edge Control**: Maintains structural details
- **HDMap Control**: AV-specific lane-level augmentation
- **LiDAR Control**: 3D geometry preservation

### References

- **Setup Guide**: [SETUP_GUIDE.md](SETUP_GUIDE.md) - Complete installation instructions
- **Workflow Guide**: [COSMOS_TRANSFER_WORKFLOW.md](COSMOS_TRANSFER_WORKFLOW.md) - How the code works
- **Official Documentation**: [Cosmos Transfer 2.5 Docs](https://docs.nvidia.com/cosmos/latest/transfer2.5/)
- **Repository**: [nvidia-cosmos/cosmos-transfer2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5)
- **Cosmos Cookbook**: [Sim2Real Example](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-carla-sdg-augmentation/inference.html)

---

## Section D: Convert to FiftyOne

### Overview

Convert downloaded Cosmos-Drive-Dreams data to **FiftyOne** format for visualization, curation, and integration with the training pipeline.

### Quick Start

```bash
python code-examples/module_3/cosmos_dreams_to_fiftyone.py \
    --input-dir data/cosmos_dreams/raw \
    --dataset-name cosmos_dreams_sample \
    --launch-app
```

### What It Does

1. **Loads Data**: Reads captions, object info, and images
2. **Creates Dataset**: Builds FiftyOne dataset with proper structure
3. **Adds Metadata**: Includes captions, detections, clip IDs
4. **Exports**: Optionally exports to COCO format for training

### Dataset Fields

The converted FiftyOne dataset includes:

- **`filepath`**: Path to image/video file
- **`caption`**: Natural language description
- **`detections`**: Bounding boxes and labels
- **`clip_id`**: Unique clip identifier
- **`source`**: Dataset source tag
- **`tags`**: Metadata tags (has_caption, has_detections)

### Visualization

Launch the FiftyOne app to explore your dataset:

```bash
python code-examples/module_3/cosmos_dreams_to_fiftyone.py \
    --input-dir data/cosmos_dreams/raw \
    --dataset-name cosmos_dreams_sample \
    --launch-app
```

### Export for Training

Export to COCO format compatible with Module 4:

```bash
python code-examples/module_3/cosmos_dreams_to_fiftyone.py \
    --input-dir data/cosmos_dreams/raw \
    --dataset-name cosmos_dreams_sample \
    --output-dir data/cosmos_dreams/coco_format
```

---

## Section E: Use Output in Module 4 Training

### Integration with Training Pipeline

The Cosmos-Drive-Dreams dataset integrates seamlessly with Module 4's training pipeline.

### Step 1: Prepare Data Structure

Ensure your data follows the expected structure:

```
data/cosmos_dreams/
├── raw/                  # Downloaded data
├── fiftyone/            # FiftyOne dataset
└── coco_format/         # COCO format for training
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── annotations/
        ├── train.json
        ├── val.json
        └── test.json
```

### Step 2: Convert to COCO Format

If not already done, export from FiftyOne:

```python
import fiftyone as fo

dataset = fo.load_dataset("cosmos_dreams_sample")

# Export to COCO format
dataset.export(
    export_dir="data/cosmos_dreams/coco_format",
    dataset_type=fo.types.COCODetectionDataset,
    label_field="detections",
)
```

### Step 3: Train Your Model

Use the converted dataset in Module 4:

```bash
# First export to Qwen format
python code-examples/module_3/export_to_qwen_jsonl.py \
    --dataset-name your_dataset \
    --output-dir data/qwen_export

# Then train
python code-examples/module_4/train_qwen_vl.py \
    --train_file data/qwen_export/train.json \
    --eval_file data/qwen_export/val.json \
    --image_root data/qwen_export \
    --data_dir data/cosmos_dreams/coco_format \
    --epochs 10 \
    --train_batch_size 8 \
    --learning_rate 2e-5
```

### Data Format Compatibility

The COCO format includes:

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "clip_001_frame_000.jpg",
      "width": 1920,
      "height": 1080
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 0,
      "bbox": [x, y, width, height],
      "caption": "Urban driving scene with traffic lights"
    }
  ],
  "categories": [
    {"id": 0, "name": "vehicle"},
    {"id": 1, "name": "pedestrian"},
    {"id": 2, "name": "traffic_sign"}
  ]
}
```

### Tips for Training

1. **Start Small**: Use 10-20 clips for initial testing
2. **Validate Data**: Check annotations in FiftyOne before training
3. **Balance Classes**: Ensure good distribution of object classes
4. **Augment**: Use synthetic data to augment rare events
5. **Monitor**: Track training metrics in SageMaker

### Next Steps

After training:

1. **Evaluate**: Use Module 6 evaluation scripts
2. **Deploy**: Deploy to SageMaker endpoint (Module 5)
3. **Monitor**: Set up monitoring (Module 6)
4. **Iterate**: Generate more synthetic data for edge cases

---

## Troubleshooting

### Download Issues

**Problem**: "Cannot access dataset"  
**Solution**: Request access on HuggingFace and wait for approval

**Problem**: "Download failed"  
**Solution**: Check internet connection, retry with `--workers 1`

### Generation Issues

**Problem**: "Cosmos-Transfer 2.5 not found"  
**Solution**: Install following [SETUP_GUIDE.md](SETUP_GUIDE.md) or [official installation guide](https://docs.nvidia.com/cosmos/latest/transfer2.5/installation.html)

**Problem**: "Out of memory"  
**Solution**: Reduce `--num-frames` or use smaller model variant

### FiftyOne Issues

**Problem**: "No images found"  
**Solution**: Ensure you've downloaded data or generated synthetic images first

**Problem**: "Import error"  
**Solution**: Install FiftyOne: `pip install fiftyone`

---

## Additional Resources

- **Cosmos-Drive-Dreams Toolkit**: [GitHub Repository](https://github.com/nv-tlabs/Cosmos-Drive-Dreams)
- **Cosmos-Transfer1**: [Model Repository](https://github.com/nvidia-cosmos/cosmos-transfer1)
- **FiftyOne Documentation**: [docs.voxel51.com](https://docs.voxel51.com)
- **NVIDIA Research**: [research.nvidia.com/labs/dir/cosmos-transfer1](https://research.nvidia.com/labs/dir/cosmos-transfer1)

---

## Summary

This module provides a lightweight introduction to Cosmos-Drive-Dreams for AV synthetic data:

1. ✅ **Download** real-world AV data from HuggingFace
2. ✅ **Understand** how Cosmos-Transfer 2.5 generates synthetic data
3. ✅ **Convert** to FiftyOne for visualization and curation
4. ✅ **Integrate** with Module 4 training pipeline

For deep dives into Cosmos-Transfer 2.5 training, post-training, and advanced usage, refer to the official documentation and repositories linked above.

