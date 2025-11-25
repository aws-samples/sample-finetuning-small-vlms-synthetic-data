# Module 3: Synthetic Data Generation

## Overview
In this module, you'll learn how to use NVIDIA Omniverse to generate synthetic training data for your VLM, complete with automatic ground-truth labels.

**Time:** 45 minutes  
**Cost:** Varies based on EC2 instance type ($2-5/hour for GPU instances)

## Topics Covered
- NVIDIA Omniverse setup
- Synthetic data generation
- Data export and organization

## Prerequisites
- g4dn.xlarge or better GPU instance
- NVIDIA driver installed
- Docker runtime configured
- SageMaker Studio environment initialized (run the "WORKSHOP INITIALIZATION" cell in any notebook so the repository, sample data, and dependencies are in place before exporting synthetic data back into the workflow)

> **Tip:** The notebooks generated sample data under `sample-data/`. Use this module when you are ready to replace that sample set with your own synthetic dataset.

## Step 1: Set Up NVIDIA Omniverse

### Launch an EC2 instance:

**Step 1: Create a security group**
```bash
# Create security group
SG_ID=$(aws ec2 create-security-group \
    --group-name omniverse-sg \
    --description "Security group for Omniverse workstation" \
    --query 'GroupId' --output text)

echo "Security Group ID: $SG_ID"

# Allow SSH access (replace YOUR_IP with your IP address)
aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol tcp \
    --port 22 \
    --cidr YOUR_IP/32

# Allow Docker registry access
aws ec2 authorize-security-group-ingress \
    --group-id $SG_ID \
    --protocol tcp \
    --port 443 \
    --cidr 0.0.0.0/0
```

**Step 2: Find the appropriate AMI**

Use AWS Deep Learning AMI with GPU support:

```bash
# Find latest Deep Learning AMI (Ubuntu 20.04, GPU)
AMI_ID=$(aws ec2 describe-images \
    --owners amazon \
    --filters "Name=name,Values=Deep Learning AMI GPU PyTorch * (Ubuntu 20.04)*" \
    --query 'sort_by(Images, &CreationDate)[-1].ImageId' \
    --output text)

echo "AMI ID: $AMI_ID"
```

**Recommended AMI IDs by Region (as of October 2024):**

| Region | AMI ID | Name |
|--------|--------|------|
| us-east-1 | ami-0c7217cdde317cfec | Deep Learning AMI GPU PyTorch 2.0 (Ubuntu 20.04) |
| us-west-2 | ami-0735ea082a1534cac | Deep Learning AMI GPU PyTorch 2.0 (Ubuntu 20.04) |
| eu-west-1 | ami-0d940f23d527c3ab1 | Deep Learning AMI GPU PyTorch 2.0 (Ubuntu 20.04) |
| ap-southeast-1 | ami-0c802847a7dd848c0 | Deep Learning AMI GPU PyTorch 2.0 (Ubuntu 20.04) |

> **Note:** AMI IDs change frequently. Use the AWS CLI command above to find the latest AMI.

**Step 3: Create SSH key pair (if you don't have one)**
```bash
# Create new key pair
aws ec2 create-key-pair \
    --key-name omniverse-key \
    --query 'KeyMaterial' \
    --output text > omniverse-key.pem

# Set permissions
chmod 400 omniverse-key.pem
```

**Step 4: Launch the instance**
```bash
aws ec2 run-instances \
    --image-id $AMI_ID \
    --instance-type g4dn.xlarge \
    --key-name omniverse-key \
    --security-group-ids $SG_ID \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3"}}]' \
    --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=omniverse-workstation}]'

# Get instance ID
INSTANCE_ID=$(aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=omniverse-workstation" "Name=instance-state-name,Values=running" \
    --query 'Reservations[0].Instances[0].InstanceId' \
    --output text)

echo "Instance ID: $INSTANCE_ID"

# Get public IP
PUBLIC_IP=$(aws ec2 describe-instances \
    --instance-ids $INSTANCE_ID \
    --query 'Reservations[0].Instances[0].PublicIpAddress' \
    --output text)

echo "Public IP: $PUBLIC_IP"
echo "Connect with: ssh -i omniverse-key.pem ubuntu@$PUBLIC_IP"
```

### Install NVIDIA Container Toolkit:

**Connect to your instance:**
```bash
ssh -i omniverse-key.pem ubuntu@$PUBLIC_IP
```

**Install Docker (if not already installed):**
```bash
# Update package list
sudo apt-get update

# Install Docker
sudo apt-get install -y docker.io

# Add user to docker group
sudo usermod -aG docker $USER

# Start Docker service
sudo systemctl start docker
sudo systemctl enable docker
```

**Install NVIDIA Container Toolkit:**
```bash
# Add NVIDIA package repository
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install NVIDIA Container Toolkit
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Configure Docker to use NVIDIA runtime
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Verify GPU access
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

**Expected output:**
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 525.xx.xx    Driver Version: 525.xx.xx    CUDA Version: 12.0   |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
...
```

### Pull Omniverse container:

```bash
# Login to NVIDIA NGC (requires free NGC account)
# Get API key from: https://ngc.nvidia.com/setup/api-key
docker login nvcr.io
# Username: $oauthtoken
# Password: <your-ngc-api-key>

# Pull Omniverse Replicator container
docker pull nvcr.io/nvidia/omniverse-replicator:latest

# Verify image downloaded
docker images | grep omniverse
```

**Alternative: Use Isaac Sim container (includes Replicator):**
```bash
docker pull nvcr.io/nvidia/isaac-sim:2023.1.1
```

## Step 2: Install Python Dependencies

**On the EC2 instance:**
```bash
# Install Python packages
pip install omni-replicator-core boto3 pillow

# Or use the requirements from the repository
pip install -r requirements.txt
```

**Note:** The `omni.replicator` package is included in the Omniverse container. If running outside the container, you'll need to install Omniverse Code or Isaac Sim. Use `docker run -it --gpus all -v $(pwd):/workspace  {image}` to get started

## Step 3: Create Synthetic Data Generation Script

Create a new Python script `generate_data.py`:

```python
import omni.replicator as rep

# Configure scene
with rep.new_layer():
    # Set up camera
    camera = rep.create.camera(position=(0, 5, 10))
    
    # Add lighting
    rep.create.light(
        light_type="dome",
        intensity=1000,
        rotation=(0, 0, 45)
    )
    
    # Import 3D assets
    asset = rep.create.from_usd(
        usd_path="s3://your-bucket/assets/model.usd",
        position=(0, 0, 0)
    )

# Configure randomization
with rep.trigger.on_frame():
    # Randomize lighting
    rep.modify.light(
        light_type="dome",
        intensity=rep.distribution.uniform(500, 1500)
    )
    
    # Randomize object position
    rep.modify.pose(
        asset,
        position=rep.distribution.uniform((-2, 0, -2), (2, 0, 2))
    )

# Get account ID for S3 path
import boto3
sts = boto3.client('sts')
account_id = sts.get_caller_identity()['Account']

# Configure writer
writer = rep.WriterRegistry.get("BasicWriter")
writer.initialize(
    output_dir=f"s3://vlm-workshop-{account_id}/synthetic_data",
    rgb=True,
    bounding_box_2d=True
)

# Generate dataset
rep.orchestrator.run()
```

## Step 3: Generate Synthetic Images

Run the container:

```bash
docker run --gpus all -v $(pwd):/workspace \
    nvcr.io/nvidia/omniverse-replicator:latest \
    python generate_data.py
```

Monitor progress:

```python
import boto3

# Get account ID
sts = boto3.client('sts')
account_id = sts.get_caller_identity()['Account']

s3 = boto3.client('s3')
response = s3.list_objects_v2(
    Bucket=f'vlm-workshop-{account_id}',
    Prefix='synthetic_data'
)
print(f"Generated {len(response['Contents'])} files")
```

## Step 4: Organize Dataset

Create a dataset manifest:

```python
import json
import boto3

# Get AWS account ID
sts = boto3.client('sts')
account_id = sts.get_caller_identity()['Account']
bucket = f"vlm-workshop-{account_id}"

manifest = {
    'synthetic_images': [],
    'annotations': []
}

for obj in response['Contents']:
    if obj['Key'].endswith('.jpg'):
        manifest['synthetic_images'].append({
            'image_uri': f"s3://{bucket}/{obj['Key']}",
            'annotations': f"s3://{bucket}/{obj['Key'].replace('.jpg', '.json')}"
        })

with open('manifest.json', 'w') as f:
    json.dump(manifest, f)
```

## Step 5: Merge with Real Dataset

```python
import fiftyone as fo
import boto3

# Get AWS account ID
sts = boto3.client('sts')
account_id = sts.get_caller_identity()['Account']

# Load synthetic dataset from COCO format
# Note: Ensure your synthetic data is organized in COCO format with:
#   - images/ directory
#   - annotations.json file
dataset_synthetic = fo.Dataset("synthetic_data")

# Option 1: If data is in COCO format
data_path = f"s3://vlm-workshop-{account_id}/synthetic_data"
labels_path = f"s3://vlm-workshop-{account_id}/synthetic_data/annotations.json"

dataset_synthetic = fo.Dataset.from_dir(
    dataset_dir=data_path,
    dataset_type=fo.types.COCODetectionDataset,
    label_types=["detections"],
    tags=["synthetic"]
)

# Option 2: If data is just images, add them directly
# dataset_synthetic.add_images_dir(
#     data_path,
#     tags=["synthetic"]
# )

# Merge with real dataset (from Module 2)
dataset_real = fo.load_dataset("vlm_dataset")
dataset_synthetic.merge_samples(dataset_real)

# View combined statistics
print(f"Total samples: {len(dataset_synthetic)}")
print(f"Synthetic: {len(dataset_synthetic.match_tags('synthetic'))}")
print(f"Real: {len(dataset_synthetic.match_tags('real'))}")
```

## Validation

Verify your synthetic dataset:

```python
# View statistics
print(f"Total samples: {len(dataset_synthetic)}")
print(f"Synthetic samples: {len(dataset_synthetic.match_tags('synthetic'))}")
print(f"Real samples: {len(dataset_synthetic.match_tags('real'))}")

# Visualize samples
session = fo.launch_app(dataset_synthetic)
```

## Clean Up

```bash
# Stop EC2 instance
aws ec2 terminate-instances --instance-ids i-xxxxxxxxxx

# Optional: Remove synthetic data
# Get your account ID first:
# ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
aws s3 rm s3://vlm-workshop-${ACCOUNT_ID}/synthetic_data --recursive
```

## Troubleshooting

**Issue:** Docker GPU access denied
- **Solution:** Ensure nvidia-container-runtime is properly installed

**Issue:** Omniverse container fails to start
- **Solution:** Check GPU drivers and CUDA compatibility

**Issue:** S3 upload errors
- **Solution:** Verify IAM permissions for S3 access

## Next Steps

With your synthetic dataset generated and merged, proceed to [Module 4: Model Training](module-4-model-training.md) to fine-tune your VLM.
