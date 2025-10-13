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

## Step 1: Set Up NVIDIA Omniverse

### Launch an EC2 instance:

```bash
aws ec2 run-instances \
    --image-id ami-xxxxxxxx \
    --instance-type g4dn.xlarge \
    --key-name your-key \
    --security-group-ids sg-xxxxxxxx
```

### Install NVIDIA Container Toolkit:

```bash
curl -s -L https://nvidia.github.io/nvidia-container-runtime/gpgkey | \
  sudo apt-key add -
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-container-runtime/$distribution/nvidia-container-runtime.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-runtime.list
sudo apt-get update
sudo apt-get install -y nvidia-container-runtime
```

### Pull Omniverse container:

```bash
docker pull nvcr.io/nvidia/omniverse-replicator:latest
```

## Step 2: Create Synthetic Data Generation Script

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

# Configure writer
writer = rep.WriterRegistry.get("BasicWriter")
writer.initialize(
    output_dir="s3://vlm-workshop-{ACCOUNT_ID}/synthetic_data",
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

s3 = boto3.client('s3')
response = s3.list_objects_v2(
    Bucket='vlm-workshop-{ACCOUNT_ID}',
    Prefix='synthetic_data'
)
print(f"Generated {len(response['Contents'])} files")
```

## Step 4: Organize Dataset

Create a dataset manifest:

```python
import json

manifest = {
    'synthetic_images': [],
    'annotations': []
}

for obj in response['Contents']:
    if obj['Key'].endswith('.jpg'):
        manifest['synthetic_images'].append({
            'image_uri': f"s3://{obj['Key']}",
            'annotations': f"s3://{obj['Key'].replace('.jpg', '.json')}"
        })

with open('manifest.json', 'w') as f:
    json.dump(manifest, f)
```

## Step 5: Merge with Real Dataset

```python
import fiftyone as fo

# Load synthetic dataset
dataset_synthetic = fo.Dataset("synthetic_data")
dataset_synthetic.add_images_dir(
    "s3://vlm-workshop-{ACCOUNT_ID}/synthetic_data",
    dataset_type=fo.types.COCODetectionDataset
)

# Merge with real dataset (from Module 2)
dataset_real = fo.load_dataset("vlm_dataset")
dataset_synthetic.merge_samples(dataset_real)

# View combined statistics
print(dataset_synthetic.stats())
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
aws s3 rm s3://vlm-workshop-{ACCOUNT_ID}/synthetic_data --recursive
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
