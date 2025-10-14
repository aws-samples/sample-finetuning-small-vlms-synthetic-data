# Module 1: Environment Setup

## Overview
In this module, you'll set up your AWS environment with the necessary permissions and tools to build Vision Language Models (VLMs).

**Time:** 30 minutes  
**Cost:** No additional cost beyond AWS account

## Prerequisites
Before starting this module, ensure you've completed:
- ✅ [BEFORE_YOU_BEGIN.md](../BEFORE_YOU_BEGIN.md) - AWS account, credentials, Bedrock access
- ✅ AWS CLI installed and configured
- ✅ Python 3.9+ installed

**Quick Links:**
- 🔗 [All Console Links](../CONSOLE_LINKS.md)
- 🔗 [IAM Console](https://console.aws.amazon.com/iam/)
- 🔗 [SageMaker Console](https://console.aws.amazon.com/sagemaker/)
- 🔗 [Bedrock Console](https://console.aws.amazon.com/bedrock/)

## Topics Covered
- AWS IAM role configuration
- Amazon Bedrock access verification
- SageMaker Studio setup
- Development environment preparation

## Step 1: Configure AWS IAM Role

### Option 1: Use AWS Managed Policy (Recommended for Beginners)

1. Navigate to the IAM console
2. Click "Roles" → "Create role"
3. Select "AWS service" → "SageMaker"
4. Select "SageMaker - Execution" use case
5. Attach the following AWS managed policies:
   - `AmazonSageMakerFullAccess`
   - `AmazonBedrockFullAccess` (for Nova Pro auto-labeling)
6. Name your role: `SageMaker-VLM-Workshop-Role`
7. Click "Create role"

### Option 2: Custom Policy (Recommended for Production)

For better security, use a least-privilege policy. See [AWS SageMaker IAM Roles](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html) for details.

We've provided a ready-to-use policy in `config/iam-sagemaker-execution-policy.json`.

**Quick setup:**
```bash
# Create the policy
aws iam create-policy \
    --policy-name VLM-Workshop-SageMaker-Policy \
    --policy-document file://config/iam-sagemaker-execution-policy.json

# Create the role
aws iam create-role \
    --role-name SageMaker-VLM-Workshop-Role \
    --assume-role-policy-document '{
      "Version": "2012-10-17",
      "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": "sts:AssumeRole"
      }]
    }'

# Attach the policy
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
aws iam attach-role-policy \
    --role-name SageMaker-VLM-Workshop-Role \
    --policy-arn arn:aws:iam::${ACCOUNT_ID}:policy/VLM-Workshop-SageMaker-Policy
```

**Policy details:**

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Sid": "SageMakerTraining",
            "Effect": "Allow",
            "Action": [
                "sagemaker:CreateTrainingJob",
                "sagemaker:DescribeTrainingJob",
                "sagemaker:StopTrainingJob",
                "sagemaker:CreateModel",
                "sagemaker:CreateEndpoint",
                "sagemaker:CreateEndpointConfig",
                "sagemaker:DescribeEndpoint",
                "sagemaker:InvokeEndpoint",
                "sagemaker:DeleteEndpoint",
                "sagemaker:DeleteEndpointConfig",
                "sagemaker:DeleteModel"
            ],
            "Resource": [
                "arn:aws:sagemaker:*:*:training-job/vlm-*",
                "arn:aws:sagemaker:*:*:model/vlm-*",
                "arn:aws:sagemaker:*:*:endpoint/vlm-*",
                "arn:aws:sagemaker:*:*:endpoint-config/vlm-*"
            ]
        },
        {
            "Sid": "S3Access",
            "Effect": "Allow",
            "Action": [
                "s3:GetObject",
                "s3:PutObject",
                "s3:DeleteObject",
                "s3:ListBucket"
            ],
            "Resource": [
                "arn:aws:s3:::sagemaker-*/*",
                "arn:aws:s3:::sagemaker-*"
            ]
        },
        {
            "Sid": "ECRAccess",
            "Effect": "Allow",
            "Action": [
                "ecr:GetAuthorizationToken",
                "ecr:BatchCheckLayerAvailability",
                "ecr:GetDownloadUrlForLayer",
                "ecr:BatchGetImage"
            ],
            "Resource": "*"
        },
        {
            "Sid": "CloudWatchLogs",
            "Effect": "Allow",
            "Action": [
                "logs:CreateLogGroup",
                "logs:CreateLogStream",
                "logs:PutLogEvents",
                "logs:DescribeLogStreams"
            ],
            "Resource": "arn:aws:logs:*:*:log-group:/aws/sagemaker/*"
        },
        {
            "Sid": "BedrockAccess",
            "Effect": "Allow",
            "Action": [
                "bedrock:InvokeModel",
                "bedrock:InvokeModelWithResponseStream"
            ],
            "Resource": "arn:aws:bedrock:*::foundation-model/amazon.nova-*"
        }
    ]
}
```

**Important Security Notes:**
- The custom policy limits access to resources with `vlm-*` prefix
- S3 access is restricted to SageMaker default buckets
- Bedrock access is limited to Nova models only
- For production, further restrict by account ID and region

## Step 2: Verify Amazon Bedrock Access

**⚠️ CRITICAL:** Verify Bedrock access before proceeding to Module 2.

### Check Bedrock Access:

1. **Open Bedrock Console**
   - 🔗 [Bedrock Model Access](https://console.aws.amazon.com/bedrock/home#/modelaccess)
   - Ensure you're in `us-east-1` region (top right)

2. **Verify Nova Pro Access**
   - Look for "Amazon Nova Pro"
   - Status should show "Access granted" with green checkmark
   - If "Pending" or "Not requested", see [BEFORE_YOU_BEGIN.md](../BEFORE_YOU_BEGIN.md#5%EF%B8%8F%E2%83%A3-request-amazon-bedrock-access)

3. **Test Access via CLI**
   ```bash
   aws bedrock list-foundation-models \
       --region us-east-1 \
       --query 'modelSummaries[?contains(modelId, `nova-pro`)].modelId' \
       --output table
   ```

   **Expected output:**
   ```
   --------------------------------
   |  ListFoundationModels        |
   +------------------------------+
   |  amazon.nova-pro-v1:0        |
   +------------------------------+
   ```

**If access is not granted:**
- Request access takes 5 minutes (usually instant)
- See [BEFORE_YOU_BEGIN.md](../BEFORE_YOU_BEGIN.md#5%EF%B8%8F%E2%83%A3-request-amazon-bedrock-access) for detailed steps

## Step 3: Launch SageMaker Studio

### Create SageMaker Studio Domain:

1. **Open SageMaker Console**
   - 🔗 [SageMaker Studio](https://console.aws.amazon.com/sagemaker/home#/studio)

2. **Create Studio Domain** (if not exists)
   - Click "Create Studio domain" (orange button)
   - **Setup method:** Choose "Quick setup" (recommended)
   - **Name:** `vlm-workshop-domain`
   - **Execution role:** Select the role created in Step 1
   - Click "Submit"
   - **Wait time:** 5-10 minutes

3. **Launch Studio** (if domain exists)
   - Select your domain
   - Click "Launch" → "Studio"
   - **Wait time:** 2-3 minutes for first launch

4. **Verify Studio is Running**
   - Studio interface should load in new tab
   - You should see file browser on left
   - Launcher tab in center

**Troubleshooting:**
- If Studio fails to launch, check VPC settings
- Ensure IAM role has correct permissions
- See [Troubleshooting Guide](../docs/TROUBLESHOOTING.md)

## Step 4: Create S3 Bucket

First, get your AWS account ID and set your region:

```bash
# Get your AWS account ID
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
echo "Your AWS Account ID: $AWS_ACCOUNT_ID"

# Set your preferred region
export AWS_REGION="us-east-1"  # Change this to your preferred region
echo "Using region: $AWS_REGION"

# Create S3 bucket
aws s3 mb s3://vlm-workshop-${AWS_ACCOUNT_ID} --region ${AWS_REGION}

# Enable versioning (recommended)
aws s3api put-bucket-versioning \
    --bucket vlm-workshop-${AWS_ACCOUNT_ID} \
    --versioning-configuration Status=Enabled

# Add lifecycle policy to manage costs
aws s3api put-bucket-lifecycle-configuration \
    --bucket vlm-workshop-${AWS_ACCOUNT_ID} \
    --lifecycle-configuration file://config/s3-lifecycle-policy.json
```

The lifecycle policy (`config/s3-lifecycle-policy.json`) will:
- Delete training data after 30 days
- Move model artifacts to cheaper storage after 7 days
- Save ~45% on storage costs for models

## Step 5: Install Required Packages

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
