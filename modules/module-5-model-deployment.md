# Module 5: Model Deployment with SageMaker Endpoints

## Overview
In this module, you'll learn how to deploy your trained VLM to a production environment using Amazon SageMaker endpoints.

**Time:** 45 minutes  
**Cost:** $2-10/day (depending on instance type and traffic)

## Topics Covered
- Model deployment
- Endpoint configuration
- Auto-scaling setup
- Inference testing

## Prerequisites
- Completed Modules 1-4
- SageMaker Studio environment initialized (run the "WORKSHOP INITIALIZATION" cell or call `initialize_notebook()`)
- Trained model artifact produced by the production notebook (stored in S3 by Section 3)

> **Tip:** Section 5 of `notebooks/production-pipeline.ipynb` deploys the most recent model artifact, configures data capture, and demonstrates blue/green traffic shifting. Use this module for customization or to port the logic into automation pipelines.

## Step 1: Create Model

Create `inference.py` script:

```python
import torch
from transformers import AutoModelForImageClassification, AutoFeatureExtractor
from PIL import Image
import io

def model_fn(model_dir):
    model = AutoModelForImageClassification.from_pretrained(model_dir)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_dir)
    return model, feature_extractor

def input_fn(request_body, request_content_type):
    if request_content_type == "application/x-image":
        return Image.open(io.BytesIO(request_body))
    raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_object, model):
    model, feature_extractor = model
    inputs = feature_extractor(input_object, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.logits
```

Create model object:

```python
from sagemaker.pytorch import PyTorchModel

# Create model object
model = PyTorchModel(
    model_data=estimator.model_data,  # From training job
    role=role,
    framework_version="1.13.1",
    py_version="py39",
    entry_point="inference.py"
)
```

## Step 2: Deploy Endpoint

```python
# Deploy model to endpoint
predictor = model.deploy(
    initial_instance_count=1,
    instance_type="ml.g4dn.xlarge",
    endpoint_name="vlm-endpoint"
)
```

## Step 3: Configure Auto-scaling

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

## Step 4: Test Inference

```python
from PIL import Image
import torch
import time
import numpy as np

# Test single image
# Use a test image from your validation set
test_image_path = "sample-data/images/test/test_001.jpg"

with open(test_image_path, "rb") as f:
    payload = f.read()

# Get prediction
response = predictor.predict(
    payload,
    initial_args={"ContentType": "application/x-image"}
)

# Process response
predictions = torch.nn.functional.softmax(
    torch.tensor(response), dim=1
)
print(f"Predictions: {predictions}")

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

## Step 5: Monitor Endpoint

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
