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
- SageMaker Studio environment initialized (run the first cell in `notebooks/quick-poc.ipynb` or call `initialize_notebook()` from `notebook_setup.py`)
- Access to Amazon Bedrock with Nova Pro model enabled
- AWS credentials configured with Bedrock permissions

> **Tip:** The automated initialization cell installs dependencies, configures import paths, and generates sample data under `sample-data/`. You can follow this module for a deeper, step-by-step understanding or reuse the helper functions in `code-examples/module_2/` directly after initialization.

## Step 1: Load and Visualize Dataset


> **Tip:** Export your [Hugging Face access token](https://huggingface.co/docs/hub/en/security-tokens) to get better rate limits on dataset download!
```python
import fiftyone as fo
import boto3
import fiftyone as fo
from fiftyone.utils.huggingface import load_from_hub

# Option 1: Load sample Nvidia dataset
dataset = load_from_hub("dgural/nvidia-physical-ai-keyframes-sample")
dataset.persistent=True


# Option 2: Use your own data from S3 (for production)
# First, upload your images to S3:
#   aws s3 sync ./my-images s3://vlm-workshop-${ACCOUNT_ID}/real_data
# 
# Then load them:
# sts = boto3.client('sts')
# account_id = sts.get_caller_identity()['Account']
# dataset.add_dir(
#     f"s3://vlm-workshop-{account_id}/real_data",
#     dataset_type=fo.types.ImageDirectory,
#     tags=["real"]
# )

# Launch visualization
session = fo.launch_app(dataset)
```

### Uploading Your Own Data

If you have your own images, upload them to S3 first:

```bash
# Get your AWS account ID
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)

# Create S3 bucket if it doesn't exist
aws s3 mb s3://vlm-workshop-${ACCOUNT_ID} 2>/dev/null || true

# Upload your images
aws s3 sync ./my-images s3://vlm-workshop-${ACCOUNT_ID}/real_data

# Verify upload
aws s3 ls s3://vlm-workshop-${ACCOUNT_ID}/real_data/ --recursive | wc -l
```

Then use Option 2 in the code above to load from S3.

## Step 2: Configure Auto-Labeling with Amazon Nova Pro

We'll use Amazon Nova Pro, a multimodal foundation model from AWS, to automatically label images.

```python
import sys
sys.path.append('code-examples')
from module_2.auto_label_with_nova import NovaProLabeler

# Initialize Nova Pro labeler
labeler = NovaProLabeler(
    region_name='us-east-1',
    model_id='amazon.nova-pro-v1:0'
)

# Define your prompt
prompt = "Analyze this image and describe the safety level. Is it safe, caution, or danger? Provide a brief explanation."

# Test on a single image
result = labeler.label_image(
    image_path=dataset.first().filepath,
    prompt=prompt
)

if result:
    print(f"Label: {result['label']}")
    print(f"Tokens used: {result['total_tokens']}")
    
    # Add label to sample
    dataset.first()["nova_label"] = result['label']
    dataset.first()["nova_tokens"] = result['total_tokens']
    dataset.first().save()
```

## Step 3: Run Auto-Labeling on Entire Dataset

```python
import sys
sys.path.append('code-examples')
from module_2.auto_label_with_nova import auto_label_dataset

# Auto-label the entire dataset
dataset = auto_label_dataset(
    dataset_name="dgural/nvidia-physical-ai-keyframes-sample",
    prompt="Analyze this image and describe the safety level. Is it safe, caution, or danger?",
    region_name='us-east-1',
    max_samples=None,  # Set to a number for testing, None for all
    skip_existing=True  # Skip already labeled images
)

# The function will:
# 1. Process each image with Nova Pro
# 2. Add labels to the dataset as 'nova_label' field
# 3. Track costs and token usage
# 4. Show progress bar
# 5. Display summary statistics
```

**Alternative: Use the command-line script:**

```bash
python code-examples/module-2/auto_label_dataset.py \
    --dataset vlm_dataset \
    --prompt "Analyze this image and describe the safety level" \
    --region us-east-1
```

## Step 4: Review and Convert Labels

Nova Pro returns text descriptions. Convert them to categorical labels for training:

```python
import sys
sys.path.append('code-examples')
from module_2.auto_label_with_nova import create_training_labels

# Define label mapping
label_mapping = {
    'safe': 0,
    'caution': 1,
    'danger': 2
}

# Convert text labels to categories
dataset = create_training_labels(
    dataset=dataset,
    label_mapping=label_mapping,
    source_field="nova_label",
    target_field="ground_truth"
)

# Review labels in FiftyOne
session = fo.launch_app(dataset)

# Check label distribution
print("\nLabel Distribution:")
print(dataset.count_values("ground_truth.label"))
```

**Manual review:**

```python
# Filter by specific labels for review
safe_samples = dataset.match(fo.ViewField("ground_truth.label") == "0")
caution_samples = dataset.match(fo.ViewField("ground_truth.label") == "1")
danger_samples = dataset.match(fo.ViewField("ground_truth.label") == "2")

# Review in FiftyOne app
session.view = danger_samples  # Review danger labels first
```

## Validation

Verify your dataset is properly labeled:

```python
# Check label distribution (raw Nova Pro labels)
print(dataset.count_values("nova_label"))

# Check converted categorical labels
print(dataset.count_values("ground_truth.label"))

# View sample with labels
sample = dataset.first()
print(f"Image: {sample.filepath}")
print(f"Nova Label: {sample['nova_label']}")
print(f"Ground Truth: {sample['ground_truth'].label}")
```

## Cost Tracking

Monitor your Nova Pro usage:

```python
# Get cost estimate from labeler
cost_info = labeler.get_cost_estimate()

print(f"Total requests: {cost_info['total_requests']}")
print(f"Estimated cost: ${cost_info['estimated_cost_usd']:.4f}")
print(f"Cost per image: ${cost_info['estimated_cost_usd']/cost_info['total_requests']:.4f}")
```

**Typical costs:**
- ~$0.001-0.003 per image
- 1,000 images: ~$1-3
- 10,000 images: ~$10-30

## Troubleshooting

**Issue:** "ModelNotReadyException" or "AccessDeniedException"
- **Solution:** Ensure you have access to Amazon Bedrock and Nova Pro in your region
- Go to AWS Bedrock console and request model access
- Nova Pro is available in us-east-1, us-west-2, and other regions

**Issue:** Rate limiting (ThrottlingException)
- **Solution:** The script automatically retries with exponential backoff
- For large datasets, consider processing in batches
- Request quota increase if needed

**Issue:** FiftyOne visualization not loading
- **Solution:** Ensure port 5151 is accessible
- Try: `fo.launch_app(dataset, remote=True)` for remote access

**Issue:** Low labeling quality
- **Solution:** Refine your prompts with more specific instructions
- Example: "Analyze this warehouse image. Classify as: SAFE (no hazards), CAUTION (minor hazards with warnings), or DANGER (immediate hazards). Explain your reasoning."

**Issue:** Unexpected costs
- **Solution:** Test with `max_samples=10` first
- Monitor costs in AWS Cost Explorer
- Set up billing alarms

## Next Steps

With your dataset prepared and labeled, proceed to [Module 3: Synthetic Data Generation](module-3-synthetic-data-generation.md) to learn about creating synthetic data.
