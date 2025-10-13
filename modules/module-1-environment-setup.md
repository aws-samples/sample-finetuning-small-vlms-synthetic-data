# Module 1: Environment Setup

## Overview
In this module, you'll set up your AWS environment with the necessary permissions and tools to build Vision Language Models (VLMs).

**Time:** 30 minutes  
**Cost:** No additional cost beyond AWS account

## Topics Covered
- AWS IAM role configuration
- SageMaker Studio setup
- Development environment preparation

## Step 1: Configure AWS IAM Role

1. Navigate to the IAM console
2. Create a new role with these policies:

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "sagemaker:*",
                "s3:*",
                "ecr:*",
                "cloudwatch:*"
            ],
            "Resource": "*"
        }
    ]
}
```

## Step 2: Launch SageMaker Studio

1. Open the Amazon SageMaker console
2. Select "Studio" from the left navigation
3. Click "Create Studio"
4. Select the IAM role created in Step 1
5. Choose "Create Studio"

## Step 3: Create S3 Bucket

```bash
aws s3 mb s3://vlm-workshop-{ACCOUNT_ID} --region {REGION}
```

Replace `{ACCOUNT_ID}` with your AWS account ID and `{REGION}` with your preferred region.

## Step 4: Install Required Packages

Launch a new notebook in SageMaker Studio and run:

```python
!pip install fiftyone
!pip install ultralytics
!pip install transformers
```

## Validation

Verify your setup by running:

```python
import boto3
import sagemaker
import fiftyone as fo

print(f"SageMaker Version: {sagemaker.__version__}")
print(f"FiftyOne Version: {fo.__version__}")
```

If all imports succeed and versions are displayed, your environment is ready!

## Troubleshooting

**Issue:** IAM role permissions denied
- **Solution:** Ensure the role has the policies listed in Step 1

**Issue:** SageMaker Studio fails to launch
- **Solution:** Check VPC settings and ensure proper networking configuration

**Issue:** Package installation fails
- **Solution:** Ensure you're using a Python 3.9+ kernel

## Next Steps

Once your environment is configured, proceed to [Module 2: Dataset Preparation](module-2-dataset-preparation.md) to begin working with datasets.
