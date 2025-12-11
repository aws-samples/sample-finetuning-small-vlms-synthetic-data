# Module 3: Synthetic Data Generation with Cosmos-Drive-Dreams

## Overview
In this module, you'll learn how to download and work with **NVIDIA Cosmos-Drive-Dreams**, a real-world autonomous vehicle dataset and synthetic data generation pipeline. Cosmos-Drive-Dreams provides multimodal AV data (RGB, HDMap, LiDAR) and tools for generating realistic synthetic variations.

**Time:** 30-45 minutes  
**Cost:** $0 (download only) or $2-5/hour (if generating synthetic data with Cosmos-Transfer)

## Topics Covered
- Downloading Cosmos-Drive-Dreams dataset from HuggingFace
- Understanding Cosmos-Transfer1 synthetic data generation
- Converting data to FiftyOne format
- Integrating with Module 4 training pipeline

## Prerequisites
- HuggingFace account 
- Python 3.9+ installed
- `huggingface_hub` and `fiftyone` packages
- SageMaker Studio environment initialized (run the "WORKSHOP INITIALIZATION" cell in any notebook)

> **Tip:** The notebooks generated sample data under `sample-data/`. Use this module when you are ready to work with real AV data and synthetic generation.

## What is Cosmos-Drive-Dreams?

**Cosmos-Drive-Dreams** is NVIDIA's comprehensive dataset and toolkit for autonomous vehicle development:

- **Real-world driving data** from NVIDIA's fleet
- **Multimodal data**: RGB images, HDMap, LiDAR point clouds
- **Synthetic generation**: Cosmos-Transfer1 models for realistic variations
- **Rare event augmentation**: Generate safety-critical scenarios

### Key Components

- **Dataset**: Available on HuggingFace with real-world AV scenes
- **Cosmos-Transfer1**: World-to-world transfer model for synthetic generation
- **Toolkit**: Scripts for download, conversion, and integration

For detailed information, see [`code-examples/module_3/README.md`](../code-examples/module_3/README.md).

## Step 1: Download Cosmos-Drive-Dreams Dataset

### Request Access

1. Visit: https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams
2. Click "Request Access"
3. Wait for approval (usually within 24 hours)

### Install Dependencies

```bash
pip install huggingface_hub tqdm fiftyone
```

### Authenticate (if needed)

```bash
huggingface-cli login
```

### Download Dataset

If you want to skip the generation, download just the sample
```bash
python code-examples/module_3/download_sample.py \

```

Download a small subset (10 clips) for testing:

```bash
python code-examples/module_3/cosmos_dreams_download.py \
    --num-clips 10 \
    --output-dir data/cosmos_dreams/raw
```

**With LiDAR data:**
```bash
python code-examples/module_3/cosmos_dreams_download.py \
    --num-clips 10 \
    --output-dir data/cosmos_dreams/raw \
    --include-lidar
```

**What gets downloaded:**
- RGB images (from cosmos_synthetic or real data)
- Captions (natural language descriptions)
- Object annotations (bounding boxes, labels)
- HDMap data (lane lines, crosswalks, traffic signs)
- LiDAR point clouds (if `--include-lidar` specified)
- Pose data (camera and vehicle poses)

## Step 2: Convert to FiftyOne Format

Convert the downloaded data to FiftyOne for visualization and curation:

```bash
python code-examples/module_3/cosmos_dreams_to_fiftyone.py \
    --input-dir data/cosmos_dreams/raw \
    --dataset-name cosmos_dreams_sample \
    --launch-app
```

This will:
1. Load captions, object info, and images
2. Create a FiftyOne dataset with metadata
3. Launch the FiftyOne app for visualization

**Export to COCO format for training:**

VIT
```bash
python code-examples/module_3/cosmos_dreams_to_fiftyone.py \
    --input-dir data/cosmos_dreams/raw \
    --dataset-name cosmos_dreams_sample \
    --output-dir data/cosmos_dreams/coco_format
```

QWEN3-VL
python3 /home/dangural/development/datasets/cosmos-dream/export_to_qwen_jsonl.py \
    --dataset-name "Cosmos-Synthetic-Base" \
    --output-dir data/cosmos_dreams/qwen_export
## Step 3: Generate Synthetic Data (Optional)

Cosmos-Transfer 2.5 can generate realistic synthetic variations from depth, segmentation, edge, HDMap, or LiDAR inputs. This requires additional setup including a GPU instance.

> **Note:** This step is optional. You can proceed to Module 4 with just the downloaded dataset. Synthetic generation requires an EC2 GPU instance.

### Prerequisites for Generation

- Cosmos-Transfer 2.5 installation (see [SETUP_GUIDE.md](../code-examples/module_3/SETUP_GUIDE.md))
- GPU instance (see instance type recommendations below)
- HuggingFace authentication (checkpoints download automatically)

### GPU Instance Type Recommendations

Cosmos-Transfer2.5 is a 7B parameter model. You can also skip and just download the data in the next step. Choose an instance type based on your needs:

**Recommended for Production:**
- `g5.12xlarge` - 1x NVIDIA A100G (24GB) - ~$7.88/hour
  - Good balance of cost and performance

**Latest Generation (H100 - Best Value):**
- `p5.4xlarge` - 1x NVIDIA H100 80GB - ~$7.60/hour
  - Single GPU option for H100
  - Excellent price-to-performance ratio

**Maximum Performance (H100 Multi-GPU):**
- `p5.48xlarge` - 8x NVIDIA H100 80GB - ~$63/hour per GPU
  - Maximum performance for large-scale workloads

> **Note:** A100 and H100 instances may require quota increase requests in some AWS regions. Check availability before launching.

### Set Up EC2 GPU Instance (If Generating Synthetic Data)

If you plan to generate synthetic data with Cosmos-Transfer2.5, you'll need a GPU instance:

**Step 1: Create Security Group**

```bash
# Create security group
SG_ID=$(aws ec2 create-security-group \
    --group-name cosmos-gpu-sg \
    --description "Security group for Cosmos-Transfer2.5 GPU instance" \
    --query 'GroupId' --output text)

echo "Security Group ID: $SG_ID"

# Allow SSH access (replace YOUR_IP with your IP address)
aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol tcp \
    --port 22 \
    --cidr YOUR_IP/32

# Allow HTTPS for model downloads
aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol tcp \
    --port 443 \
    --cidr 0.0.0.0/0
```

**Step 2: Launch GPU Instance**

```bash
# Find latest Deep Learning AMI (Ubuntu 20.04, GPU)
AMI_ID=$(aws ec2 describe-images \
    --owners amazon \
    --filters "Name=name,Values=Deep Learning AMI GPU PyTorch * (Ubuntu 20.04)*" \
    --query 'sort_by(Images, &CreationDate)[-1].ImageId' \
    --output text)

# Create SSH key pair (if you don't have one)
aws ec2 create-key-pair \
    --key-name cosmos-gpu-key \
    --query 'KeyMaterial' \
    --output text > cosmos-gpu-key.pem

chmod 400 cosmos-gpu-key.pem

# Launch instance
# Replace INSTANCE_TYPE with your choice:
#   g4dn.xlarge (T4, $0.50/hr - budget)
#   g5.12xlarge (A10G, $7.88/hr - recommended)
#   p5.4xlarge (1x H100 80GB, $7.60/hr - best value for H100)
#   p4de.24xlarge (8x A100 80GB, $32/hr - high performance)
INSTANCE_TYPE="p5.4xlarge"  # Change this to your preferred instance type

aws ec2 run-instances \
    --image-id $AMI_ID \
    --instance-type $INSTANCE_TYPE \
    --key-name cosmos-gpu-key \
    --security-group-ids $SG_ID \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3"}}]' \
    --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=cosmos-gpu-instance}]'

# Get instance details
INSTANCE_ID=$(aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=cosmos-gpu-instance" "Name=instance-state-name,Values=running" \
    --query 'Reservations[0].Instances[0].InstanceId' \
    --output text)

PUBLIC_IP=$(aws ec2 describe-instances \
    --instance-ids $INSTANCE_ID \
    --query 'Reservations[0].Instances[0].PublicIpAddress' \
    --output text)

echo "Connect with: ssh -i cosmos-gpu-key.pem ubuntu@$PUBLIC_IP"
```

**Step 3: Install Cosmos-Transfer 2.5 on Instance**

```bash
# Connect to instance
ssh -i cosmos-gpu-key.pem ubuntu@$PUBLIC_IP

# Install system dependencies
sudo apt-get update
sudo apt-get install -y git git-lfs curl ffmpeg tree wget

# Initialize git-lfs
git lfs install

# Clone Cosmos-Transfer 2.5
git clone git@github.com:nvidia-cosmos/cosmos-transfer2.5.git
cd cosmos-transfer2.5

# Pull LFS files
git lfs pull

# Install uv (package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# Install dependencies with CUDA 12.8 support
uv sync --extra=cu128
source .venv/bin/activate

# Install HuggingFace CLI
uv tool install -U "huggingface_hub[cli]"

# Authenticate with HuggingFace
hf auth login
# Enter your HuggingFace access token when prompted

# Accept NVIDIA Open Model License
# Visit: https://huggingface.co/nvidia/Cosmos-Guardrail1

# Verify installation
python --version
# Should show: Python 3.10.x
python -c "import sys; print(sys.executable)"
# Should show: /path/to/cosmos-transfer2.5/.venv/bin/python
```

**Step 4: Verify GPU Access**

```bash
# Check NVIDIA driver (must be >=570.124.06)
nvidia-smi

# Verify CUDA version (must be 12.8.1 compatible)
nvcc --version

# Verify PyTorch CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"
```

For detailed installation instructions, see:
- [Cosmos Transfer 2.5 Installation Guide](https://docs.nvidia.com/cosmos/latest/transfer2.5/installation.html)

### Generate Synthetic Data

```bash
python code-examples/module_3/cosmos_dreams_generate.py \
    --hdmap-dir data/cosmos_dreams/raw/3d_lanelines \
    --lidar-dir data/cosmos_dreams/raw/lidar_raw \
    --output-dir data/cosmos_dreams/synthetic \
    --num-frames 100
```

**Note:** Full generation requires Cosmos-Transfer 2.5 installation. See [`code-examples/module_3/SETUP_GUIDE.md`](../code-examples/module_3/SETUP_GUIDE.md) for complete setup instructions.

### How It Works

Cosmos-Transfer 2.5 uses:
- **Multimodal conditioning**: Depth/segmentation/edge/HDMap/LiDAR → realistic video
- **Video diffusion model**: Advanced model for temporal consistency
- **Control-based generation**: Preserves structural information while transforming appearance
- **Automatic checkpoint management**: Downloads models on-demand from HuggingFace

See [`code-examples/module_3/COSMOS_TRANSFER_WORKFLOW.md`](../code-examples/module_3/COSMOS_TRANSFER_WORKFLOW.md) for detailed workflow explanation.

## Step 4: Prepare for Training

### Export to COCO Format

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

### Verify Structure

Ensure your data follows the expected structure:

```
data/cosmos_dreams/coco_format/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── annotations/
    ├── train.json
    ├── val.json
    └── test.json
```

## Step 5: Use in Module 4 Training

Train your model with the Cosmos-Drive-Dreams data:

```bash
# First export to Qwen format
python code-examples/module_3/export_to_qwen_json.py \
    --dataset-name cosmos_synthetic \
    --output-dir data/qwen_export

# Then train
python code-examples/module_4/train_qwen_vl.py \
    --train_file data/qwen_export/train.json \
    --eval_file data/qwen_export/val.json \
    --image_root data/qwen_export \
    --num_train_epochs 10 \
    --per_device_train_batch_size 8 \
    --learning_rate 2e-5
```

## Validation

Verify your dataset:

```python
import fiftyone as fo

dataset = fo.load_dataset("cosmos_dreams_sample")

# View statistics
print(f"Total samples: {len(dataset)}")
print(f"Samples with captions: {len(dataset.exists('caption'))}")


# Visualize
session = fo.launch_app(dataset)
```

## Clean Up

```bash
# Remove downloaded data (optional)
rm -rf data/cosmos_dreams/raw

# Remove FiftyOne dataset (optional)
python -c "import fiftyone as fo; fo.delete_dataset('cosmos_dreams_sample')"

# Stop EC2 GPU instance (if you created one for synthetic generation)
INSTANCE_ID=$(aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=cosmos-gpu-instance" "Name=instance-state-name,Values=running" \
    --query 'Reservations[0].Instances[0].InstanceId' \
    --output text)

if [ ! -z "$INSTANCE_ID" ]; then
    aws ec2 terminate-instances --instance-ids $INSTANCE_ID
    echo "Terminating GPU instance: $INSTANCE_ID"
fi
```

## Troubleshooting

**Issue:** "Cannot access dataset"  
**Solution:** Request access on HuggingFace and wait for approval

**Issue:** "Download failed"  
**Solution:** Check internet connection, retry with fewer workers

**Issue:** "No images found"  
**Solution:** Ensure you've downloaded data or generated synthetic images first

**Issue:** "Cosmos-Transfer 2.5 not found"  
**Solution:** Install following [SETUP_GUIDE.md](../code-examples/module_3/SETUP_GUIDE.md) or [official installation guide](https://docs.nvidia.com/cosmos/latest/transfer2.5/installation.html)

**Issue:** "Cannot connect to EC2 instance"  
**Solution:** Check security group allows SSH from your IP, verify key permissions (`chmod 400 cosmos-gpu-key.pem`)

**Issue:** "GPU not detected on EC2 instance"  
**Solution:** Verify instance type has GPU (g4dn.xlarge or better), check NVIDIA drivers are installed

## Additional Resources

- **Setup Guide**: [`code-examples/module_3/SETUP_GUIDE.md`](../code-examples/module_3/SETUP_GUIDE.md) - Complete installation instructions
- **Workflow Guide**: [`code-examples/module_3/COSMOS_TRANSFER_WORKFLOW.md`](../code-examples/module_3/COSMOS_TRANSFER_WORKFLOW.md) - How the code works
- **Detailed Documentation**: [`code-examples/module_3/README.md`](../code-examples/module_3/README.md)
- **Cosmos-Drive-Dreams Toolkit**: [GitHub Repository](https://github.com/nv-tlabs/Cosmos-Drive-Dreams)
- **Cosmos-Transfer 2.5**: [Official Documentation](https://docs.nvidia.com/cosmos/latest/transfer2.5/)
- **Cosmos-Transfer 2.5 Repository**: [GitHub](https://github.com/nvidia-cosmos/cosmos-transfer2.5)
- **Cosmos Cookbook**: [Sim2Real Example](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-carla-sdg-augmentation/inference.html)
- **Dataset**: [HuggingFace Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams)

## Next Steps

With your Cosmos-Drive-Dreams dataset downloaded and converted, proceed to [Module 4: Model Training](module-4-model-training.md) to fine-tune your VLM.
