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
- Trained model artifact in S3
- SageMaker execution role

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
with open("test_image.jpg", "rb") as f:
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
def test_endpoint_performance(predictor, test_images, batch_size=32):
    latencies = []
    accuracies = []
    
    for i in range(0, len(test_images), batch_size):
        batch = test_images[i:i+batch_size]
        start_time = time.time()
        
        # Get predictions
        responses = [
            predictor.predict(img) 
            for img in batch
        ]
        
        latency = time.time() - start_time
        latencies.append(latency)
        
        # Calculate accuracy
        correct = sum(1 for pred, true in zip(responses, true_labels) 
                     if pred.argmax() == true)
        accuracies.append(correct / len(batch))
    
    return {
        "avg_latency": np.mean(latencies),
        "p95_latency": np.percentile(latencies, 95),
        "avg_accuracy": np.mean(accuracies)
    }

# Run performance test
results = test_endpoint_performance(predictor, test_images)
print(f"Performance Results: {results}")
```

## Step 5: Monitor Endpoint

```python
import json

# Create CloudWatch dashboard
cloudwatch = boto3.client('cloudwatch')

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
```

## Validation

```python
# Verify endpoint health
sagemaker_client = boto3.client('sagemaker')
endpoint_status = sagemaker_client.describe_endpoint(
    EndpointName=predictor.endpoint_name
)
print(f"Endpoint Status: {endpoint_status['EndpointStatus']}")

# Test endpoint performance
test_results = test_endpoint_performance(predictor, test_images)
print(f"Average Latency: {test_results['avg_latency']:.2f}s")
print(f"P95 Latency: {test_results['p95_latency']:.2f}s")
print(f"Average Accuracy: {test_results['avg_accuracy']:.2%}")
```

## Clean Up

```python
# Delete endpoint
predictor.delete_endpoint()

# Delete endpoint configuration
sagemaker_client.delete_endpoint_config(
    EndpointConfigName=predictor.endpoint_name
)

# Delete model
sagemaker_client.delete_model(
    ModelName=predictor.endpoint_name
)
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
