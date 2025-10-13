# Quick Start Guide

Get started with fine-tuning Small Vision Language Models in under 10 minutes!

## Prerequisites
- AWS Account with admin access
- Python 3.9 or higher
- Basic familiarity with AWS services

## Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_ORG/finetuning-small-vlms-synthetic-data.git
cd finetuning-small-vlms-synthetic-data
```

## Step 2: Set Up AWS Credentials

Configure your AWS credentials:

```bash
aws configure
```

Enter your:
- AWS Access Key ID
- AWS Secret Access Key
- Default region (e.g., `us-east-1`)
- Default output format (e.g., `json`)

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 4: Validate Your Environment

```bash
python code-examples/module-1/setup_validation.py
```

You should see:
```
✓ SageMaker Version: X.X.X
✓ FiftyOne Version: X.X.X
✓ AWS Account ID: XXXXXXXXXXXX
✓ All checks passed! Environment is ready.
```

## Step 5: Launch SageMaker Studio

1. Open the [Amazon SageMaker Console](https://console.aws.amazon.com/sagemaker/)
2. Click **Studio** in the left navigation
3. Click **Create Studio** (if not already created)
4. Follow the setup wizard

## Step 6: Start the Workshop

Open the first module and begin your journey:

📖 [Module 1: Environment Setup](modules/module-1-environment-setup.md)

## Estimated Costs

| Component | Instance Type | Duration | Estimated Cost |
|-----------|--------------|----------|----------------|
| SageMaker Studio | ml.t3.medium | 5 hours | $0.50 |
| Training Job | ml.g4dn.xlarge | 1 hour | $0.75 |
| Synthetic Data Gen | g4dn.xlarge | 1 hour | $0.53 |
| **Total** | | | **~$2-5** |

> **Note:** Costs vary by region and usage. Always clean up resources after completion.

## Need Help?

- 📚 Check the [troubleshooting sections](modules/) in each module
- 💬 Open an [issue](https://github.com/YOUR_ORG/finetuning-small-vlms-synthetic-data/issues)
- 📖 Review [AWS SageMaker documentation](https://docs.aws.amazon.com/sagemaker/)

## What's Next?

After completing the setup:
1. Follow the modules in sequence
2. Experiment with different model architectures
3. Try your own datasets
4. Share your results with the community!

Happy learning! 🚀
