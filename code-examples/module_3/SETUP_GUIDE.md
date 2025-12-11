# Cosmos Transfer 2.5 Setup Guide

Complete installation and setup guide for Cosmos Transfer 2.5 in Module 3.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Local Installation](#local-installation)
3. [Docker Container Setup](#docker-container-setup-optional)
4. [EC2 GPU Instance Setup](#ec2-gpu-instance-setup)
5. [HuggingFace Authentication](#huggingface-authentication)
6. [Verification](#verification)
7. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements

Based on [official Cosmos Transfer 2.5 setup](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/setup.md):

- **GPU**: NVIDIA GPUs with Ampere architecture (RTX 30 Series, A100) or newer
  - **Note**: Blackwell GPUs require Docker (virtual environment not supported yet)
- **NVIDIA Driver**: >=570.124.06 compatible with [CUDA 12.8.1](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-component-versions)
- **OS**: Linux x86-64
- **glibc**: >=2.35 (e.g., Ubuntu >=22.04)
- **Python**: 3.10 (required)
- **Storage**: ~50GB free space (checkpoints downloaded on-demand)
- **Memory**: 32GB+ RAM recommended

**AWS EC2 Instance Recommendations:**
- Minimum: `g4dn.xlarge` - 1x NVIDIA T4 (16GB) - ~$0.50/hour
- Recommended: `g5.12xlarge` - 1x NVIDIA A10G (24GB) - ~$7.88/hour
- Best Value: `p5.4xlarge` - 1x NVIDIA H100 80GB - ~$7.60/hour
- High Performance: `p5.48xlarge` - 8x NVIDIA H100 80GB - ~$63/hour per GPU

### Accounts Required

1. **GitHub Account**: For cloning the repository (SSH key recommended)
2. **HuggingFace Account**: For model access
   - Sign up: https://huggingface.co/join
   - Generate access token: https://huggingface.co/settings/tokens
   - Set token to **Read** permission

---

## Local Installation

### Step 1: Install Git LFS

Cosmos Transfer 2.5 uses Git LFS for large files:

```bash
# Install git-lfs
sudo apt install git-lfs

# Initialize git-lfs
git lfs install
```

### Step 2: Clone Repository

```bash
# Using SSH (recommended)
git clone git@github.com:nvidia-cosmos/cosmos-transfer2.5.git
cd cosmos-transfer2.5

# Pull LFS files
git lfs pull

# Or using HTTPS
git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5.git
cd cosmos-transfer2.5
git lfs pull
```

### Step 3: Install System Dependencies

```bash
# Install required system packages
sudo apt install curl ffmpeg tree wget
```

### Step 4: Install uv Package Manager

`uv` is a fast Python package manager used by Cosmos Transfer 2.5.

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Add to PATH (add to ~/.bashrc for persistence)
source $HOME/.local/bin/env

# Verify installation
uv --version
```

### Step 5: Install Dependencies

**Important**: Use `--extra=cu128` for CUDA 12.8 support.

```bash
# Install all dependencies and create virtual environment with CUDA 12.8
uv sync --extra=cu128

# Activate virtual environment
source .venv/bin/activate

# Verify Python environment
which python
# Should show: /path/to/cosmos-transfer2.5/.venv/bin/python
python --version
# Should show: Python 3.10.x
```

**Alternative**: Install into existing conda environment:
```bash
uv sync --extra=cu128 --active --inexact
```

**Note**: For Blackwell GPUs, you must use Docker (see Docker section below).

### Step 6: Install HuggingFace CLI

```bash
# Install HuggingFace CLI tool
uv tool install -U "huggingface_hub[cli]"

# Verify installation
hf --version
```

### Step 7: Authenticate with HuggingFace

```bash
# Login with your access token
hf auth login

# Enter your HuggingFace token when prompted
# Token format: hf_xxxxxxxxxxxxxxxxxxxxx
```

**Important**: 
- Accept the [NVIDIA Open Model License Agreement](https://huggingface.co/nvidia/Cosmos-Guardrail1)
- Checkpoints are downloaded automatically during inference and post-training
- To modify checkpoint cache location, set the `HF_HOME` environment variable

### Step 8: Verify Installation

```bash
# Check Python environment
python --version
# Should show: Python 3.10.x (required)

# Check CUDA (if GPU available)
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"
# Should show: CUDA 12.8.x

# Check GPU and driver
nvidia-smi
# Verify driver version >=570.124.06

# Check inference script exists
ls examples/inference.py
# Should show: examples/inference.py
```

---

## Docker Container Setup (Optional)

For Blackwell GPUs or if you prefer containerized environments:

### Prerequisites

- Docker installed
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed

### Build Container

```bash
cd cosmos-transfer2.5

# For Ampere - Hopper GPUs
image_tag=$(docker build -f Dockerfile -q .)

# For Blackwell GPUs
image_tag=$(docker build -f docker/nightly.Dockerfile -q .)
```

### Run Container

```bash
docker run -it --gpus all --ipc=host --rm \
    -v .:/workspace \
    -v /workspace/.venv \
    -v /root/.cache:/root/.cache \
    $image_tag
```

**Optional arguments:**
- `--ipc=host`: Use host system's shared memory (required for parallel torchrun)
- `-v /root/.cache:/root/.cache`: Mount host cache to avoid re-downloading

**Note**: If `--ipc=host` is not allowed by security policy, increase `--shm-size`:
```bash
docker run -it --gpus all --shm-size=8g --rm ...
```

---

## EC2 GPU Instance Setup

If you're running on AWS EC2, follow these steps:

### Step 1: Launch GPU Instance

See [Module 3 documentation](../../modules/module-3-synthetic-data-generation.md) for detailed EC2 setup instructions.

**Quick launch:**
```bash
# Create security group
SG_ID=$(aws ec2 create-security-group \
    --group-name cosmos-gpu-sg \
    --description "Security group for Cosmos-Transfer 2.5 GPU instance" \
    --query 'GroupId' --output text)

# Allow SSH (replace YOUR_IP)
aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol tcp \
    --port 22 \
    --cidr YOUR_IP/32

# Launch instance (example: p5.4xlarge)
aws ec2 run-instances \
    --image-id ami-xxxxx \
    --instance-type p5.4xlarge \
    --key-name your-key \
    --security-group-ids $SG_ID \
    --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=cosmos-gpu}]'
```

### Step 2: Connect to Instance

```bash
# Get public IP
PUBLIC_IP=$(aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=cosmos-gpu" "Name=instance-state-name,Values=running" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' \
    --output text)

# Connect
ssh -i your-key.pem ubuntu@$PUBLIC_IP
```

### Step 3: Install on EC2

Follow the [Local Installation](#local-installation) steps above, starting from Step 1.

**Note**: On EC2 Deep Learning AMI, you may need to:
- Install Git LFS: `sudo apt-get install -y git-lfs && git lfs install`
- Install system dependencies: `sudo apt-get install -y curl ffmpeg tree wget`
- Configure SSH keys for GitHub access (if using SSH clone)
- Verify NVIDIA driver: `nvidia-smi` (should show >=570.124.06)
- Check CUDA: `nvcc --version` (should show CUDA 12.8.x)

---

## HuggingFace Authentication

### Generate Access Token

1. Go to: https://huggingface.co/settings/tokens
2. Click "New token"
3. Name: `cosmos-transfer2.5`
4. Type: **Read** (default is fine-grained)
5. Click "Generate token"
6. **Copy the token immediately** (you won't see it again)

### Accept Model License

1. Visit: https://huggingface.co/nvidia/Cosmos-Guardrail1
2. Click "Accept" on the NVIDIA Open Model License Agreement
3. This is required before checkpoints can be downloaded

### Login via CLI

```bash
# Login
hf auth login

# Enter your token when prompted
# Token: hf_xxxxxxxxxxxxxxxxxxxxx

# Verify login
hf whoami
# Should show your HuggingFace username
```

---

## Verification

### Test Installation

```bash
# Navigate to cosmos-transfer2.5 directory
cd cosmos-transfer2.5
source .venv/bin/activate

# Check that inference script exists
ls examples/inference.py
# Should show: examples/inference.py

# Test Python imports (basic check)
python -c "import sys; print('Python OK')"
```

### Test with Simple Example

Once you have input data ready, you can test:

```bash
# Create a simple test params file
cat > test_params.json << EOF
{
  "video_path": "path/to/your/input_video.mp4",
  "output_dir": "test_output",
  "control_weight": 1.0,
  "prompt_path": "test_prompt.json",
  "depth": {
    "control_path": "path/to/your/depth_video.mp4"
  }
}
EOF

# Create test prompt
cat > test_prompt.json << EOF
{
  "prompt": "Realistic driving scene",
  "negative_prompt": "Cartoon, game graphics, unrealistic"
}
EOF

# Run inference (this will download checkpoints on first run)
python examples/inference.py --params_file test_params.json
```

**Note**: First run will download model checkpoints (~50GB), which may take time.

---

## Troubleshooting

### Issue: "uv: command not found"

**Solution:**
```bash
# Reinstall uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# Or add to PATH permanently
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

### Issue: "git lfs: command not found"

**Solution:**
```bash
# Install git-lfs
sudo apt install git-lfs
git lfs install

# Re-clone repository with LFS
git lfs pull
```

### Issue: "Permission denied (publickey)" when cloning

**Solution:**
```bash
# Use HTTPS instead
git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5.git

# Or set up SSH keys
ssh-keygen -t ed25519 -C "your_email@example.com"
# Add public key to GitHub: https://github.com/settings/keys
```

### Issue: "CUDA not available" or "CUDA version mismatch"

**Solution:**
```bash
# Check NVIDIA driver (must be >=570.124.06)
nvidia-smi

# Check CUDA version (must be 12.8.1 compatible)
nvcc --version

# Verify PyTorch CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"

# If CUDA mismatch, reinstall with correct CUDA version
uv sync --extra=cu128
```

### Issue: "Python version mismatch" (not 3.10)

**Solution:**
```bash
# Cosmos Transfer 2.5 requires Python 3.10
# Check current version
python --version

# If not 3.10, create new environment with Python 3.10
# Or use Docker container which has correct Python version
```

### Issue: "HuggingFace authentication failed"

**Solution:**
```bash
# Re-authenticate
hf auth login

# Check token permissions
# Token must have "Read" access

# Verify login
hf whoami
```

### Issue: "Checkpoint download failed"

**Solution:**
```bash
# Ensure you've accepted the license
# Visit: https://huggingface.co/nvidia/Cosmos-Guardrail1

# Check internet connection
ping huggingface.co

# Verify authentication
hf whoami

# Check HF_HOME environment variable (if set)
echo $HF_HOME

# Checkpoints download automatically during inference
# No manual download needed
```

### Issue: "Out of memory" during inference

**Solution:**
- Use a larger GPU instance (H100 instead of T4)
- Reduce batch size in params file
- Use gradient checkpointing
- Close other GPU processes: `nvidia-smi` to check

---

## Next Steps

After installation:

1. **Download Cosmos-Drive-Dreams data**:
   ```bash
   python code-examples/module_3/cosmos_dreams_download.py --num-clips 10
   ```

2. **Generate synthetic data**:
   ```bash
   python code-examples/module_3/cosmos_dreams_generate.py \
       --input-video data/cosmos_dreams/raw/input_video.mp4 \
       --control-type depth \
       --control-video data/cosmos_dreams/raw/depth_video.mp4
   ```

3. **Convert to FiftyOne**:
   ```bash
   python code-examples/module_3/cosmos_dreams_to_fiftyone.py \
       --input-dir data/cosmos_dreams/synthetic
   ```

---

## Additional Resources

- **Official Installation Guide**: https://docs.nvidia.com/cosmos/latest/transfer2.5/installation.html
- **Quickstart Guide**: https://docs.nvidia.com/cosmos/latest/transfer2.5/quickstart_guide.html
- **Repository**: https://github.com/nvidia-cosmos/cosmos-transfer2.5
- **Cosmos Cookbook**: https://nvidia-cosmos.github.io/cosmos-cookbook/
- **Troubleshooting**: See [Module 3 README](README.md) troubleshooting section

---

## Summary Checklist

- [ ] System requirements met (Ubuntu >=22.04, Python 3.10, NVIDIA driver >=570.124.06)
- [ ] Git LFS installed and initialized
- [ ] GitHub account with SSH key or HTTPS access
- [ ] Cosmos-Transfer 2.5 repository cloned with `git lfs pull`
- [ ] System dependencies installed (`curl ffmpeg tree wget`)
- [ ] `uv` package manager installed
- [ ] Dependencies installed (`uv sync --extra=cu128`)
- [ ] Virtual environment activated
- [ ] HuggingFace account created
- [ ] HuggingFace access token generated (Read permission)
- [ ] HuggingFace CLI installed and authenticated
- [ ] NVIDIA Open Model License accepted (Cosmos-Guardrail1)
- [ ] GPU instance launched (if using EC2)
- [ ] CUDA 12.8 verified (`nvidia-smi`, `torch.cuda.is_available()`)
- [ ] Test inference successful

---

**Last Updated**: 2025-01-27  
**Cosmos Transfer Version**: 2.5

