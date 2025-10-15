# Module 4: Model Training on SageMaker

## Overview
In this module, you'll learn how to fine-tune a Vision Language Model using Amazon SageMaker's managed training infrastructure.

**Time:** 60 minutes  
**Cost:** $5-20 (depending on instance type and training duration)

## Topics Covered
- Dataset preparation for training
- Model selection
- Training configuration
- Hyperparameter optimization
- Distributed training setup

## Prerequisites
- Completed Modules 1-3
- SageMaker Studio environment initialized (the "WORKSHOP INITIALIZATION" cell installs dependencies and populates `sample-data/`)
- Training data exported to S3 (the production notebook uploads the generated or curated dataset automatically)

> **Tip:** Section 3 of `notebooks/production-pipeline.ipynb` orchestrates the training job end-to-end. Use this module for deeper understanding or when customizing beyond the baseline notebook.

## Step 1: Prepare Training Manifest

```python
import json
import boto3

# Create SageMaker manifest
manifest = []
for sample in dataset:
    entry = {
        "source-ref": sample.filepath,
        "class-label": sample.predictions.label,
        "class-label-confidence": sample.predictions.confidence,
        "annotations": {
            "class_id": sample.predictions.label,
            "confidence": sample.predictions.confidence,
            "detections": [
                {
                    "bbox": det.bounding_box,
                    "label": det.label,
                    "confidence": det.confidence
                }
                for det in sample.detections
            ]
        }
    }
    manifest.append(entry)

# Save manifest
with open("manifest.jsonl", "w") as f:
    for entry in manifest:
        f.write(json.dumps(entry) + "\n")

# Upload to S3
s3 = boto3.client("s3")
sts = boto3.client('sts')
account_id = sts.get_caller_identity()['Account']

s3.upload_file(
    "manifest.jsonl",
    f"vlm-workshop-{account_id}",
    "training/manifest.jsonl"
)
```

## Step 2: Split Dataset

```python
# Create train/val/test splits
train = dataset.take(percent=70, seed=42)
val = dataset.take(percent=15, seed=42)
test = dataset.take(percent=15, seed=42)

# Get account ID for S3 paths
import boto3
sts = boto3.client('sts')
account_id = sts.get_caller_identity()['Account']

# Export splits
train.export(
    export_dir=f"s3://vlm-workshop-{account_id}/training/train",
    dataset_type=fo.types.COCODetectionDataset
)
val.export(
    export_dir=f"s3://vlm-workshop-{account_id}/training/val",
    dataset_type=fo.types.COCODetectionDataset
)
test.export(
    export_dir=f"s3://vlm-workshop-{account_id}/training/test",
    dataset_type=fo.types.COCODetectionDataset
)
```

## Step 3: Select Model Architecture

Create `train.py` script:

```python
import torch
from transformers import AutoModelForImageClassification, AutoFeatureExtractor
import pytorch_lightning as pl

class VLModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = AutoModelForImageClassification.from_pretrained(
            "google/vit-base-patch16-224"
        )
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            "google/vit-base-patch16-224"
        )
    
    def training_step(self, batch, batch_idx):
        inputs = self.feature_extractor(batch["image"], return_tensors="pt")
        outputs = self.model(**inputs, labels=batch["labels"])
        self.log("train_loss", outputs.loss)
        return outputs.loss
    
    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=2e-5)
```

## Step 4: Configure Training Job (Notebook Shortcut)

```python
from sagemaker.pytorch import PyTorch

estimator = PyTorch(
    entry_point='train.py',
    source_dir=str(project_root / 'code-examples/module_4'),
    role=role,
    framework_version='2.0.0',
    py_version='py310',
    instance_count=prod_config.TRAINING_INSTANCE_COUNT,
    instance_type=prod_config.TRAINING_INSTANCE_TYPE,
    hyperparameters=hyperparameters,
    output_path=f's3://{bucket}/{project_name}/models',
    use_spot_instances=True,
    max_wait=7200,
    max_run=3600
)
```

The production notebook constructs this estimator after logging hyperparameters and dataset locations to SageMaker Experiments.

```python
import sagemaker
from sagemaker.pytorch import PyTorch
from sagemaker import get_execution_role

# Get execution role (when running in SageMaker Studio)
try:
    role = get_execution_role()
except:
    # If running locally, specify your role ARN
    role = "arn:aws:iam::YOUR_ACCOUNT_ID:role/SageMaker-VLM-Workshop-Role"

print(f"Using IAM role: {role}")

# Define hyperparameters
hyperparameters = {
    "epochs": 10,
    "train_batch_size": 32,
    "eval_batch_size": 64,
    "learning_rate": 2e-5,
    "warmup_steps": 500,
    "model_name": "google/vit-base-patch16-224"  # Hugging Face model
}

# Create estimator
estimator = PyTorch(
    entry_point="train.py",
    source_dir="./",
    role=role,
    framework_version="2.0.0",
    py_version="py310",
    instance_count=1,
    instance_type="ml.g4dn.xlarge",
    hyperparameters=hyperparameters,
    metric_definitions=[
        {"Name": "train:loss", "Regex": "train_loss=([0-9\\.]+)"},
        {"Name": "val:accuracy", "Regex": "val_accuracy=([0-9\\.]+)"}
    ]
)
```

## Step 5: Launch Training

```python
# Get account ID
import boto3
sts = boto3.client('sts')
account_id = sts.get_caller_identity()['Account']

# Start training
estimator.fit({
    "train": f"s3://vlm-workshop-{account_id}/training/train",
    "val": f"s3://vlm-workshop-{account_id}/training/val"
})
```

## Step 6: Hyperparameter Tuning (Optional)

```python
from sagemaker.tuner import HyperparameterTuner, ContinuousParameter, CategoricalParameter

# Define hyperparameter ranges
hyperparameter_ranges = {
    "learning_rate": ContinuousParameter(1e-6, 1e-4, scaling_type="Auto"),
    "train_batch_size": CategoricalParameter([16, 32, 64])
}

# Create tuner
tuner = HyperparameterTuner(
    estimator,
    objective_metric_name="val:accuracy",
    hyperparameter_ranges=hyperparameter_ranges,
    metric_definitions=metric_definitions,
    max_jobs=4,
    max_parallel_jobs=2
)

# Launch tuning
tuner.fit({
    "train": f"s3://vlm-workshop-{account_id}/training/train",
    "val": f"s3://vlm-workshop-{account_id}/training/val"
})
```

## Step 7: Monitor Training Progress

```python
# Get training logs
logs = estimator.latest_training_job.logs()

# Plot training metrics
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(logs["train:loss"])
plt.title("Training Loss")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.show()
```

## Validation

```python
# Verify dataset statistics
print("Dataset Statistics:")
print(f"Total samples: {len(dataset)}")
print(f"Train samples: {len(train)}")
print(f"Val samples: {len(val)}")
print(f"Test samples: {len(test)}")

# Check label distribution
print("\nLabel Distribution:")
print(dataset.count_values("predictions.label"))

# Evaluate on test set
test_metrics = estimator.evaluate(
    test_data=f"s3://vlm-workshop-{account_id}/training/test"
)
print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
```

## Clean Up

```bash
# Stop training jobs
estimator.latest_training_job.stop()

# Optional: Delete training data
# Get your account ID first:
# ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
aws s3 rm s3://vlm-workshop-${ACCOUNT_ID}/training --recursive
```

## Troubleshooting

**Issue:** Training job fails to start
- **Solution:** Check IAM role permissions and instance availability

**Issue:** Out of memory errors
- **Solution:** Reduce batch size or use larger instance type

**Issue:** Poor model performance
- **Solution:** Increase training data, adjust hyperparameters, or try different model architecture

## Next Steps

With your model trained, proceed to [Module 5: Model Deployment](module-5-model-deployment.md) to deploy your model using SageMaker endpoints.
