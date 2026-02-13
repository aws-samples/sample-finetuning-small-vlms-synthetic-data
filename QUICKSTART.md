# Quick Start Guide

Get started with fine-tuning Small Vision Language Models in under 10 minutes!

## ⚠️ Before You Start

**Have you completed the prerequisites?**

If this is your first time, start with:
👉 **[BEFORE_YOU_BEGIN.md](BEFORE_YOU_BEGIN.md)** (30-45 minutes)

This guide covers:
- Creating AWS account
- Installing AWS CLI
- Getting AWS credentials
- Requesting Bedrock access
- Creating HuggingFace account and requesting dataset access
- Setting up billing alerts

**If you've already done the above**, continue with this quick start guide.

---

## Prerequisites
- ✅ AWS Account with admin access
- ✅ AWS CLI installed and configured
- ✅ Python 3.9 or higher installed
- ✅ Bedrock access requested (takes 5 minutes)
- ✅ Basic familiarity with AWS services

**Need help?** See [BEFORE_YOU_BEGIN.md](BEFORE_YOU_BEGIN.md)

## Step 1: Get the Repository

```bash
# If you have the repository URL, clone it:
git clone <your-repository-url>
cd finetuning-small-vlms-synthetic-data

# Or if you already have it, navigate to the directory:
cd path/to/finetuning-small-vlms-synthetic-data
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

## Step 3: Launch SageMaker Studio

1. Open the [Amazon SageMaker Console](https://console.aws.amazon.com/sagemaker/)
2. Click **Studio** in the left navigation
3. Click **Create Studio** (if not already created)
4. Follow the setup wizard

## Step 4: Initialize the Workshop Environment

1. In Studio, open a **System terminal** and clone this repository if you have not already:
   ```bash
   git clone https://github.com/aws-samples/finetuning-small-vlms-with-synthetic-data.git
   ```
2. Open either notebook under `notebooks/` (`quick-poc.ipynb` or `production-pipeline.ipynb`).
3. **Run the first cell** titled "CELL 1: WORKSHOP INITIALIZATION". It will:
   - Install Python dependencies from `requirements.txt`
   - Configure notebook paths
   - Generate sample data (if missing)

You are ready to begin once the cell prints `✅ INITIALIZATION COMPLETE`.

## Step 5: Choose Your Path

### 🚀 Fast Path: Notebooks (Recommended)

**For Decision-Makers (30 minutes):**
- Open [Quick PoC Notebook](notebooks/quick-poc.ipynb) in SageMaker Studio
- Run all cells to validate the stack
- Get cost projections and decision metrics

**For Production Engineers (2 hours):**
- Open [Production Pipeline Notebook](notebooks/production-pipeline.ipynb) in SageMaker Studio
- Build complete MLOps pipeline end-to-end
- Deploy production-ready model with monitoring

### 📚 Educational Path: Modules (4-5 hours)

For deep learning and theory:

📖 [Module 1: Environment Setup](modules/module-1-environment-setup.md)

Then follow modules 2-6 in sequence.

## Estimated Costs

| Component | Instance Type | Duration | Estimated Cost |
|-----------|--------------|----------|----------------|
| SageMaker Studio | ml.t3.medium | 5 hours | $0.50 |
| Training Job | ml.g4dn.xlarge | 1 hour | $0.75 |
| Synthetic Data Gen | g4dn.xlarge | 1 hour | $0.53 |
| **Total** | | | **~$2-5** |

> **Note:** Costs vary by region and usage. Always clean up resources after completion.

## Need Help?

- 📚 Check the [troubleshooting guide](docs/TROUBLESHOOTING.md)
- 📖 Review [FAQ](docs/FAQ.md) for common questions
- 📖 Check [AWS SageMaker documentation](https://docs.aws.amazon.com/sagemaker/)
- 💡 See [glossary](docs/GLOSSARY.md) for term definitions

## What's Next?

After completing the setup:
1. Follow the modules in sequence
2. Experiment with different model architectures
3. Try your own datasets
4. Share your results with the community!

Happy learning! 🚀
