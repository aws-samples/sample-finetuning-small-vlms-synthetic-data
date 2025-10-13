# Module 2: Dataset Preparation

## Overview
In this module, you'll learn how to use Voxel51 FiftyOne and foundation models to automatically label your dataset and prepare it for training.

**Time:** 60 minutes  
**Cost:** Minimal (compute costs for running foundation models)

## Topics Covered
- Dataset loading and visualization
- Auto-labeling with foundation models
- Dataset curation and quality control
- Training manifest preparation

## Prerequisites
- Completed Module 1
- FiftyOne installed
- Access to foundation models via Hugging Face or SageMaker JumpStart

## Step 1: Load and Visualize Dataset

```python
import fiftyone as fo
import boto3

# Create dataset
dataset = fo.Dataset("vlm_dataset")

# Add real data (if available)
dataset.add_dir(
    "s3://vlm-workshop-{ACCOUNT_ID}/real_data",
    dataset_type=fo.types.ImageDirectory,
    tags=["real"]
)

# Launch visualization
session = fo.launch_app(dataset)
```

## Step 2: Configure Auto-Labeling Models

```python
# Define your prompt
prompt = "describe the danger level inside this image"

# Get answer from Claude API
answer = claude_api(dataset.first().filepath, prompt)
claude_output_from_prompt = parse_answer(answer)

# Add label to sample
dataset.first()["auto-label"] = claude_output_from_prompt
dataset.first().save()
```

## Step 3: Run Auto-Labeling

```python
# Function to process single image
def auto_label_image(sample, prompt):
    # VQA with foundation model
    results = claude_api(sample.filepath, prompt)
    claude_output_from_prompt = parse_answer(results)
    sample["auto-label"] = claude_output_from_prompt
    return sample

# Process entire dataset
with fo.ProgressBar() as pb:
    for sample in pb(dataset):
        sample = auto_label_image(sample, prompt)
        sample.save()
```

## Step 4: Quality Control

```python
# Find low confidence predictions
low_conf = dataset.match(
    F("predictions.confidence") < 0.7
)
print(f"Found {len(low_conf)} samples with low confidence")

# Create view for manual review
review_view = low_conf.sort_by("predictions.confidence")
session.view = review_view
```

## Validation

Verify your dataset is properly labeled:

```python
# Check label distribution
print(dataset.count_values("auto-label"))

# View sample with labels
sample = dataset.first()
print(f"Image: {sample.filepath}")
print(f"Label: {sample['auto-label']}")
```

## Troubleshooting

**Issue:** Foundation model API errors
- **Solution:** Check API credentials and rate limits

**Issue:** FiftyOne visualization not loading
- **Solution:** Ensure port 5151 is accessible

**Issue:** Low labeling quality
- **Solution:** Refine your prompts and consider using multiple models

## Next Steps

With your dataset prepared and labeled, proceed to [Module 3: Synthetic Data Generation](module-3-synthetic-data-generation.md) to learn about creating synthetic data.
