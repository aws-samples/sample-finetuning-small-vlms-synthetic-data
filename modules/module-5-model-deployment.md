# Module 5: Model Deployment with SageMaker Endpoints

## Overview
In this module, you'll learn how to deploy your trained VLM to a production environment using Amazon SageMaker endpoints.

**Time:** 45 minutes  
**Cost:** $2-10/day (depending on instance type and traffic)

## Topics Covered
- Model deployment for VIT and Qwen3-VL models
- Endpoint configuration
- Auto-scaling setup
- Inference testing

## Quick Reference

### VIT (Vision Transformer) Deployment
- **Use Case**: Image classification tasks
- **Inference Script**: `code-examples/module_5/inference.py`
- **Model Type**: `AutoModelForImageClassification`
- **Instance Types**: `ml.g4dn.xlarge` (GPU) or `ml.m5.xlarge` (CPU)
- **Output**: Classification predictions with class probabilities

### Qwen3-VL Deployment
- **Use Case**: Vision-language tasks (image captioning, VQA, scene understanding)
- **Inference Script**: `code-examples/module_5/inference_qwen.py`
- **Model Type**: Auto-detects `Qwen3VLForConditionalGeneration`, `Qwen3VLMoeForConditionalGeneration`, `Qwen2_5_VLForConditionalGeneration`, or `Qwen2VLForConditionalGeneration`
- **Default**: `Qwen/Qwen3-VL-4B-Instruct` (matches training script default)
- **Instance Types**: `ml.g5.xlarge` minimum (24GB GPU required)
- **Output**: Generated text responses based on image + text prompts

## Prerequisites
- Completed Modules 1-4
- SageMaker Studio environment initialized (run the "WORKSHOP INITIALIZATION" cell or call `initialize_notebook()`)
- Trained model artifact produced by the production notebook (stored in S3 by Section 3)

> **Tip:** Section 5 of `notebooks/production-pipeline.ipynb` deploys the most recent model artifact, configures data capture, and demonstrates blue/green traffic shifting. Use this module for customization or to port the logic into automation pipelines.

## Step 1: Prepare Inference Script

### Option A: Deploy VIT (Vision Transformer) Model

Use the provided inference script for image classification models:

```python
# File: code-examples/module_5/inference.py
# This script is already available in the codebase
```

The script handles:
- Loading `AutoModelForImageClassification` models (e.g., Google ViT, DeiT)
- Image preprocessing
- Classification predictions

### Option B: Deploy Qwen3-VL Model

Use the provided inference script for Qwen vision-language models:

```python
# File: code-examples/module_5/inference_qwen.py
# This script is already available in the codebase
```

The script handles:
- Loading `Qwen2_5_VLForConditionalGeneration` or `Qwen3-VL-4B-Instruct` models
- LoRA adapter loading (if fine-tuned)
- Vision-language prompt processing
- Text generation from images

## Step 2: Create Model Object

### For VIT Models

```python
from sagemaker.pytorch import PyTorchModel
import sagemaker

# Get execution role
role = sagemaker.get_execution_role()

# Create model object for VIT
# model_data can be from training job or S3 path
vit_model = PyTorchModel(
    model_data="s3://your-bucket/path/to/vit-model.tar.gz",  # Or estimator.model_data
    role=role,
    framework_version="2.0.0",
    py_version="py310",
    entry_point="code-examples/module_5/inference.py",  # Use VIT inference script
    source_dir="code-examples/module_5"  # Include any helper files
)
```

### For Qwen3-VL Models

```python
from sagemaker.pytorch import PyTorchModel
import sagemaker

# Get execution role
role = sagemaker.get_execution_role()

# Create model object for Qwen3-VL
# Note: Qwen models require additional dependencies
qwen_model = PyTorchModel(
    model_data="s3://your-bucket/path/to/qwen-model.tar.gz",  # From train_qwen_vl.py output
    role=role,
    framework_version="2.0.0",
    py_version="py310",
    entry_point="code-examples/module_5/inference_qwen.py",  # Use Qwen inference script
    source_dir="code-examples/module_5",
    dependencies=["requirements.txt"],  # Include qwen-vl-utils and other deps
    env={
        "HF_HOME": "/opt/ml/model"  # HuggingFace cache location
    }
)
```

**Note:** For Qwen models, ensure your `requirements.txt` includes:
```
transformers>=4.40.0
qwen-vl-utils
torch>=2.0.0
accelerate
peft
bitsandbytes
```

## Step 3: Deploy Endpoint

### For VIT Models

```python
# Deploy VIT model to endpoint
# VIT models are smaller and can run on CPU or smaller GPUs
vit_predictor = vit_model.deploy(
    initial_instance_count=1,
    instance_type="ml.g4dn.xlarge",  # GPU instance for faster inference
    # Alternative: ml.m5.xlarge for CPU-only (cheaper but slower)
    endpoint_name="vit-classification-endpoint"
)
```

### For Qwen3-VL Models

```python
# Deploy Qwen3-VL model to endpoint
# Qwen models require GPU instances due to size
qwen_predictor = qwen_model.deploy(
    initial_instance_count=1,
    instance_type="ml.g5.2xlarge",  # Minimum: 24GB GPU memory required
    # Alternative options:
    # - ml.g5.xlarge (24GB) for Qwen2.5-VL-3B
    # - ml.g5.2xlarge (24GB) for Qwen3-VL-4B
    # - ml.p3.2xlarge (16GB V100) - may work but slower
    # - ml.p4d.24xlarge (40GB A100) - for larger models
    endpoint_name="qwen3-vl-endpoint",
    wait=True  # Wait for deployment to complete
)
```

**Instance Type Recommendations:**
- **VIT Models**: `ml.g4dn.xlarge` (1x T4, 16GB) or `ml.m5.xlarge` (CPU, cheaper)
- **Qwen2.5-VL-3B**: `ml.g5.xlarge` (1x A10G, 24GB)
- **Qwen3-VL-4B**: `ml.g5.2xlarge` (1x A10G, 24GB) minimum
- **Qwen3-VL-7B+**: `ml.g5.4xlarge` (1x A10G, 24GB) or larger

## Step 4: Configure Auto-scaling

```python
import boto3

# Create auto-scaling policy
scaling_policy = {
    "TargetValue": 70,  # Target CPU utilization
    "ScaleInCooldown": 60,  # Cooldown after scale in
    "ScaleOutCooldown": 60,  # Cooldown after scale out
    "MinCapacity": 1,
    "MaxCapacity": 4
}

# Apply auto-scaling
client = boto3.client('application-autoscaling')
client.register_scalable_target(
    ServiceNamespace='sagemaker',
    ResourceId=f'endpoint/{predictor.endpoint_name}/variant/AllTraffic',
    ScalableDimension='sagemaker:variant:DesiredInstanceCount',
    MinCapacity=scaling_policy['MinCapacity'],
    MaxCapacity=scaling_policy['MaxCapacity']
)

client.put_scaling_policy(
    PolicyName='VLMScalingPolicy',
    ServiceNamespace='sagemaker',
    ResourceId=f'endpoint/{predictor.endpoint_name}/variant/AllTraffic',
    ScalableDimension='sagemaker:variant:DesiredInstanceCount',
    PolicyType='TargetTrackingScaling',
    TargetTrackingScalingPolicyConfiguration={
        'TargetValue': scaling_policy['TargetValue'],
        'ScaleInCooldown': scaling_policy['ScaleInCooldown'],
        'ScaleOutCooldown': scaling_policy['ScaleOutCooldown']
    }
)
```

## Step 5: Test Inference

### Test VIT Model

```python
from PIL import Image
import torch
import time
import numpy as np

# Test single image
test_image_path = "sample-data/images/test/test_001.jpg"

with open(test_image_path, "rb") as f:
    payload = f.read()

# Get prediction from VIT endpoint
response = vit_predictor.predict(
    payload,
    initial_args={"ContentType": "application/x-image"}
)

# Process response (classification)
if isinstance(response, dict):
    # If using output_fn that returns JSON
    predicted_class = response["predicted_class"]
    predictions = response["predictions"]
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {predictions[0][predicted_class]:.4f}")
else:
    # If returning raw logits
    predictions = torch.nn.functional.softmax(
        torch.tensor(response), dim=1
    )
    predicted_class = int(torch.argmax(predictions, dim=1))
    print(f"Predictions: {predictions}")
    print(f"Predicted class: {predicted_class}")
```

### Test Qwen3-VL Model

```python
from PIL import Image
import json

# Test single image with text prompt
test_image_path = "sample-data/images/test/test_001.jpg"

# Option 1: Image only (uses default prompt)
with open(test_image_path, "rb") as f:
    payload = f.read()

response = qwen_predictor.predict(
    payload,
    initial_args={"ContentType": "application/x-image"}
)

print(f"Qwen Response: {response}")

# Option 2: Image with custom prompt
# Prepare JSON payload with image and prompt
with open(test_image_path, "rb") as f:
    image_bytes = f.read()
    image_hex = image_bytes.hex()

payload_json = json.dumps({
    "image": image_hex,
    "prompt": "Describe the driving scene and identify any potential hazards."
})

response = qwen_predictor.predict(
    payload_json,
    initial_args={"ContentType": "application/json"}
)

print(f"Qwen Response with prompt: {response}")

# Batch testing
def test_endpoint_performance(predictor, test_image_paths, true_labels, batch_size=8):
    """
    Test endpoint performance with multiple images.
    
    Args:
        predictor: SageMaker predictor
        test_image_paths: List of paths to test images
        true_labels: List of true labels (integers)
        batch_size: Number of images to process at once
    """
    latencies = []
    accuracies = []
    
    for i in range(0, len(test_image_paths), batch_size):
        batch_paths = test_image_paths[i:i+batch_size]
        batch_labels = true_labels[i:i+batch_size]
        
        start_time = time.time()
        
        # Get predictions for batch
        predictions = []
        for img_path in batch_paths:
            with open(img_path, "rb") as f:
                payload = f.read()
            response = predictor.predict(
                payload,
                initial_args={"ContentType": "application/x-image"}
            )
            pred_class = torch.argmax(torch.tensor(response))
            predictions.append(pred_class.item())
        
        latency = time.time() - start_time
        latencies.append(latency / len(batch_paths))  # Per-image latency
        
        # Calculate accuracy
        correct = sum(1 for pred, true in zip(predictions, batch_labels) 
                     if pred == true)
        accuracies.append(correct / len(batch_paths))
    
    return {
        "avg_latency_per_image": np.mean(latencies),
        "p95_latency": np.percentile(latencies, 95),
        "avg_accuracy": np.mean(accuracies),
        "total_images": len(test_image_paths)
    }

# Prepare test data
import glob
import json

# Load test images and labels
test_image_paths = sorted(glob.glob("sample-data/images/test/*.jpg"))

# Load annotations to get true labels
with open("sample-data/annotations/test.json", "r") as f:
    test_annotations = json.load(f)

# Create mapping of image_id to category_id
image_to_label = {
    ann['image_id']: ann['category_id'] 
    for ann in test_annotations['annotations']
}

# Get labels in same order as images
true_labels = [
    image_to_label[img_info['id']] 
    for img_info in test_annotations['images']
]

# Run performance test
print(f"Testing with {len(test_image_paths)} images...")
results = test_endpoint_performance(predictor, test_image_paths, true_labels)
print(f"\nPerformance Results:")
print(f"  Average latency per image: {results['avg_latency_per_image']:.3f}s")
print(f"  P95 latency: {results['p95_latency']:.3f}s")
print(f"  Average accuracy: {results['avg_accuracy']:.2%}")
```

## Step 6: Test Model Locally Before Deployment

**Important:** Always test your trained model locally before deploying to SageMaker. This saves time and money!

### Quick Local Test Script

Use the provided test script to verify your trained model works correctly:

```bash
# Test single image
python code-examples/module_5/test_qwen_local.py \
    --model_dir outputs/qwen2_5_vl_3b_lora \
    --image_path data/qwen_export/images/000001.jpg \
    --prompt "Describe the driving scene and identify any hazards."
```

```bash
# Test batch of images
python code-examples/module_5/test_qwen_local.py \
    --model_dir outputs/qwen2_5_vl_3b_lora \
    --image_dir data/qwen_export/images \
    --prompt "Describe the driving scene and identify any hazards."
```

### Manual Testing (Python)

You can also test manually using the inference functions:

```python
from pathlib import Path
from PIL import Image
import sys

# Add module 5 to path
sys.path.insert(0, "code-examples/module_5")
from inference_qwen import model_fn, predict_fn

# Load your trained model
model_dir = "outputs/qwen2_5_vl_3b_lora"  # Your training output_dir
model, processor = model_fn(model_dir)  # Returns 2-tuple, matches VIT pattern
# Model type is stored in model._model_type if needed

# Load test image
image_path = "data/qwen_export/images/000001.jpg"
image = Image.open(image_path)

# Run inference
prompt = "Describe the driving scene and identify any hazards."
response = predict_fn(
    input_object={"image": image, "prompt": prompt},
    model=(model, processor),
    prompt=prompt
)

print(f"Model Response: {response}")
```

### Verify Model Artifacts

Before deploying, ensure your model directory contains:

```bash
# Check model directory structure
ls -la outputs/qwen2_5_vl_3b_lora/

# Should include:
# - adapter_model.safetensors (LoRA weights)
# - adapter_config.json (LoRA configuration)
# - tokenizer.json, tokenizer_config.json (tokenizer files)
# - processor files (if separate from tokenizer)
```

If files are missing, the model won't load properly in SageMaker.

### Common Local Testing Issues

**Issue:** Model fails to load
- **Solution:** 
  - Check that `output_dir` from training contains all necessary files
  - Verify base model can be downloaded from HuggingFace (check internet/HF token)
  - Ensure LoRA adapter files are present

**Issue:** CUDA out of memory
- **Solution:** 
  - Test on CPU: modify `model_fn` to use `device_map="cpu"`
  - Or use smaller test images
  - Close other GPU processes

**Issue:** Wrong responses or low quality
- **Solution:** 
  - Verify training completed successfully (check training logs)
  - Test with validation set images that model saw during training
  - Check that prompt format matches training data format

## Step 7: Monitor Endpoint

```python
import json
import boto3

# Get current region from SageMaker session
sess = sagemaker.Session()
region = sess.boto_region_name

# Create CloudWatch dashboard
cloudwatch = boto3.client('cloudwatch', region_name=region)

dashboard = {
    "widgets": [
        {
            "type": "metric",
            "properties": {
                "metrics": [
                    ["AWS/SageMaker", "Invocations", "EndpointName", predictor.endpoint_name],
                    [".", "ModelLatency", ".", "."],
                    [".", "CPUUtilization", ".", "."]
                ],
                "period": 300,
                "stat": "Average",
                "region": region,
                "title": "Endpoint Metrics"
            }
        }
    ]
}

cloudwatch.put_dashboard(
    DashboardName="VLMEndpointDashboard",
    DashboardBody=json.dumps(dashboard)
)

print(f"✓ Dashboard created: https://console.aws.amazon.com/cloudwatch/home?region={region}#dashboards:name=VLMEndpointDashboard")
```

## Validation

```python
# Verify endpoint health
sagemaker_client = boto3.client('sagemaker')
endpoint_status = sagemaker_client.describe_endpoint(
    EndpointName=predictor.endpoint_name
)
print(f"Endpoint Status: {endpoint_status['EndpointStatus']}")

# Test endpoint performance (using variables from earlier section)
test_results = test_endpoint_performance(predictor, test_image_paths, true_labels)
print(f"Average Latency per Image: {test_results['avg_latency_per_image']:.3f}s")
print(f"P95 Latency: {test_results['p95_latency']:.3f}s")
print(f"Average Accuracy: {test_results['avg_accuracy']:.2%}")
print(f"Total Images Tested: {test_results['total_images']}")
```

## Clean Up

**⚠️ IMPORTANT:** Endpoints cost money even when idle. Always delete when done testing.

```python
import boto3

# Get endpoint details before deletion
sagemaker_client = boto3.client('sagemaker')
endpoint_desc = sagemaker_client.describe_endpoint(
    EndpointName=predictor.endpoint_name
)
endpoint_config_name = endpoint_desc['EndpointConfigName']

# Get model name from endpoint config
endpoint_config = sagemaker_client.describe_endpoint_config(
    EndpointConfigName=endpoint_config_name
)
model_name = endpoint_config['ProductionVariants'][0]['ModelName']

print(f"Deleting endpoint: {predictor.endpoint_name}")
print(f"Deleting endpoint config: {endpoint_config_name}")
print(f"Deleting model: {model_name}")

# Delete endpoint (this also stops billing)
predictor.delete_endpoint()
print("✓ Endpoint deleted")

# Delete endpoint configuration
sagemaker_client.delete_endpoint_config(
    EndpointConfigName=endpoint_config_name
)
print("✓ Endpoint config deleted")

# Delete model
sagemaker_client.delete_model(
    ModelName=model_name
)
print("✓ Model deleted")

# Verify deletion
import time
time.sleep(5)
try:
    sagemaker_client.describe_endpoint(EndpointName=predictor.endpoint_name)
    print("⚠️ Warning: Endpoint still exists")
except:
    print("✓ Verified: All resources deleted")
```

**Quick cleanup (alternative):**
```python
# Simple one-liner (but doesn't clean up config/model)
predictor.delete_endpoint()

# Then manually delete leftover resources in console:
# https://console.aws.amazon.com/sagemaker/home#/endpoints
# https://console.aws.amazon.com/sagemaker/home#/models
```

## Troubleshooting

**Issue:** Endpoint fails to deploy
- **Solution:** Check model artifacts and IAM permissions

**Issue:** High latency
- **Solution:** Use larger instance type or enable model compilation

**Issue:** Auto-scaling not working
- **Solution:** Verify CloudWatch metrics and scaling policies

## Next Steps

With your model deployed, proceed to [Module 6: Monitoring and Optimization](module-6-monitoring-optimization.md) to learn about monitoring and optimizing your model's performance.
