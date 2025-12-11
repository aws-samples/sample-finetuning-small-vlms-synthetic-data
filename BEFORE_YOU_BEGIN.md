# Before You Begin

**⏱️ Time Required:** 30-45 minutes  
**💰 Cost:** $0 (all setup is free)

Complete these prerequisite steps before starting the workshop. This ensures you have all necessary accounts, credentials, and access permissions.

## Where to Run the Notebooks

You have two options for running the hands-on notebooks:

**Option 1: Local IDE** (VS Code, Kiro, etc.)
- Run notebooks on your local machine
- Requires Python 3.9+ and AWS CLI configured

**Option 2: SageMaker Studio**
- Run notebooks in AWS cloud environment
- No local Python setup needed

**⚠️ Important:** Regardless of where you run the notebooks, you **must create a SageMaker Studio domain** to visualize and manage the resources created by the notebooks, including:
- Model Monitor dashboards
- Inference endpoints
- Training jobs
- Model registry

> 💡 **Note:** If you're using the **hands-on notebooks**, you can skip synthetic data generation setup. The notebooks use pre-generated sample data. Synthetic data generation with NVIDIA Cosmos-Drive-Dreams is only covered in **Module 3** for those following the informational modules.

---

## ✅ Prerequisites Checklist

### Essential (Required for Notebooks):
- [ ] AWS Account created
- [ ] AWS CLI installed
- [ ] AWS credentials configured
- [ ] Python 3.9+ installed
- [ ] Git installed
- [ ] Billing alerts configured

### Optional (Module-Specific):
- [ ] **Bedrock access** - Required for Quick PoC and auto-labeling (Module 2)
- [ ] **HuggingFace account** - Required for downloading Cosmos-Drive-Dreams dataset (Module 3 - not in notebooks)

---

## Create AWS Account (If Needed)

### If you don't have an AWS account:

1. **Go to AWS Sign Up**
   - 🔗 [https://aws.amazon.com/free/](https://aws.amazon.com/free/)
   - Click "Create a Free Account"

2. **Provide Information**
   - Email address
   - Password
   - AWS account name

3. **Contact Information**
   - Full name
   - Phone number
   - Address

4. **Payment Information**
   - Credit/debit card (required, but free tier available)
   - You won't be charged unless you exceed free tier limits

5. **Verify Identity**
   - Phone verification
   - Enter code received via SMS/call

6. **Select Support Plan**
   - Choose "Basic Support - Free"

7. **Wait for Activation**
   - Takes 5-10 minutes
   - Check email for confirmation

### If you already have an AWS account:
- ✅ Skip to step 2

---

## Create SageMaker Studio Domain

**⚠️ REQUIRED:** You need a SageMaker Studio domain to visualize and manage resources created by the notebooks (Model Monitor, endpoints, training jobs, etc.).

### Quick Setup (Recommended):

1. **Open SageMaker Console**
   - 🔗 [https://console.aws.amazon.com/sagemaker/](https://console.aws.amazon.com/sagemaker/)
   - **Important:** Select region `us-east-1` (top right)

2. **Navigate to Domains**
   - Click "Admin configurations" in left sidebar
   - Click "Domains"
   - 🔗 Direct link: [SageMaker Domains](https://console.aws.amazon.com/sagemaker/home?region=us-east-1#/studio)

3. **Create Domain**
   - Select "Create domain" button
   - Choose "Quick setup" (recommended for workshop)
   - Click "Set up"

4. **Wait for Creation**
   - Status will show "Pending"
   - **Wait time:** 5-10 minutes
   - Status will change to "InService" when ready
   - ☕ Good time for a coffee break!

5. **Verify Domain Created**
   - You should see your domain listed with status "InService"
   - Note the domain name (e.g., `quick-setup-domain`)

### What Quick Setup Creates:

- ✅ SageMaker Studio domain with default settings
- ✅ Default execution role with necessary permissions
- ✅ VPC and security groups
- ✅ User profile for accessing Studio

### Access SageMaker Studio (Optional):

If you want to run notebooks in SageMaker Studio instead of locally:

1. From the Domains page, click your domain name
2. Select "Add user" if needed.
3. Under "User profiles", click "Launch" → "Studio"
4. Wait for Studio to load (first time takes 2-3 minutes)
5. Select JupyterLab
6. You can now upload and run notebooks in Studio

### Cost Note:

- Domain creation is **free**
- You only pay when running notebooks or training jobs
- Studio notebooks on `ml.t3.medium` cost ~$0.05/hour
- Remember to stop instances when not in use!

### Troubleshooting:

**If domain creation fails:**
- Check you have admin permissions
- Ensure you're in a supported region (us-east-1 recommended)
- Try "Quick setup" instead of custom setup
- See [SageMaker Domain Setup Guide](https://docs.aws.amazon.com/sagemaker/latest/dg/gs-studio-onboard.html)

---

## Install Prerequisites

### Install AWS CLI

**Windows:**
```powershell
# Download and run installer
msiexec.exe /i https://awscli.amazonaws.com/AWSCLIV2.msi

# Verify installation
aws --version
```

**macOS:**
```bash
# Using Homebrew
brew install awscli

# Or download installer
curl "https://awscli.amazonaws.com/AWSCLIV2.pkg" -o "AWSCLIV2.pkg"
sudo installer -pkg AWSCLIV2.pkg -target /

# Verify installation
aws --version
```

**Linux:**
```bash
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
sudo ./aws/install

# Verify installation
aws --version
```

**Expected output:** `aws-cli/2.x.x Python/3.x.x ...`

🔗 **Full instructions:** [AWS CLI Installation Guide](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)

---

### Install Python 3.9+

**Check current version:**
```bash
python --version
# or
python3 --version
```

**If you need to install:**
- **Windows:** Download from [python.org](https://www.python.org/downloads/)
- **macOS:** `brew install python@3.10`
- **Linux:** `sudo apt install python3.10` (Ubuntu/Debian)

---

### Install Git

**Check if installed:**
```bash
git --version
```

**If needed:**
- **Windows:** Download from [git-scm.com](https://git-scm.com/download/win)
- **macOS:** `brew install git` or comes with Xcode
- **Linux:** `sudo apt install git`

---

## Create AWS IAM User and Get Credentials

### Step-by-Step:

1. **Sign in to AWS Console**
   - 🔗 [https://console.aws.amazon.com/](https://console.aws.amazon.com/)
   - Use your root account credentials

2. **Open IAM Console**
   - 🔗 [https://console.aws.amazon.com/iam/](https://console.aws.amazon.com/iam/)
   - Or search for "IAM" in the AWS console search bar

3. **Create New User**
   - Click "Users" in left sidebar
   - Click "Create user" button
   - 🔗 Direct link: [Create IAM User](https://console.aws.amazon.com/iam/home#/users$new)

4. **Set User Details**
   - **User name:** `vlm-workshop-user`
   - ✅ Check "Provide user access to the AWS Management Console" (optional)
   - Click "Next"

5. **Set Permissions**
   - Select "Attach policies directly"
   - Search and select these policies:
     - ✅ `AdministratorAccess` (for workshop simplicity)
     - **Note:** For production, use least-privilege policies from `config/`
   - Click "Next"

6. **Review and Create**
   - Review settings
   - Click "Create user"

7. **Create Access Keys**
   - Click on the newly created user
   - Go to "Security credentials" tab
   - Scroll to "Access keys" section
   - Click "Create access key"
   - Select "Command Line Interface (CLI)"
   - Check "I understand" checkbox
   - Click "Next"
   - Add description: "VLM Workshop"
   - Click "Create access key"

8. **Save Credentials** ⚠️ IMPORTANT
   - **Access key ID:** `AKIAIOSFODNN7EXAMPLE`
   - **Secret access key:** `wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY`
   - Click "Download .csv file" to save
   - ⚠️ **You can only see the secret key once!**
   - Store securely (password manager recommended)

---

## Configure AWS Credentials

### Configure AWS CLI:

```bash
aws configure
```

**Enter when prompted:**
```
AWS Access Key ID [None]: <paste your access key>
AWS Secret Access Key [None]: <paste your secret key>
Default region name [None]: us-east-1
Default output format [None]: json
```

### Verify Configuration:

```bash
# Check credentials work
aws sts get-caller-identity
```

**Expected output:**
```json
{
    "UserId": "AIDAI...",
    "Account": "123456789012",
    "Arn": "arn:aws:iam::123456789012:user/vlm-workshop-user"
}
```

### Security Best Practices:

✅ **DO:**
- Store credentials in `~/.aws/credentials` (default location)
- Use IAM users, not root account
- Enable MFA on IAM user (recommended)
- Rotate access keys regularly

❌ **DON'T:**
- Commit credentials to Git
- Share credentials
- Use root account for daily tasks
- Hardcode credentials in code

---

## Request Amazon Bedrock Access

**⚠️ CRITICAL:** You must request access to Bedrock models before Module 2.

### Step-by-Step:

1. **Open Bedrock Console**
   - 🔗 [https://console.aws.amazon.com/bedrock/](https://console.aws.amazon.com/bedrock/)
   - **Important:** Select region `us-east-1` (top right)

2. **Request Model Access**
   - Click "Model access" in left sidebar
   - 🔗 Direct link: [Bedrock Model Access](https://console.aws.amazon.com/bedrock/home#/modelaccess)
   - Click "Manage model access" (orange button)

3. **Select Models**
   - Find "Amazon" section
   - ✅ Check "Amazon Nova Pro" (required for this workshop)
   - ✅ Check "Amazon Nova Lite" (optional, cheaper alternative)
   - ✅ Check "Amazon Nova Micro" (optional)

4. **Submit Request**
   - Scroll to bottom
   - Click "Request model access"
   - **Wait time:** Usually instant, max 5 minutes

5. **Verify Access**
   - Refresh the page
   - Status should show "Access granted" with green checkmark
   - If "Pending", wait a few minutes and refresh

### Supported Regions for Nova Pro:
- ✅ us-east-1 (N. Virginia) - **Recommended**
- ✅ us-west-2 (Oregon)
- ✅ eu-west-1 (Ireland)
- ✅ ap-southeast-1 (Singapore)

**Note:** If you use a different region, update it in Module 2 code.

---

## Create HuggingFace Account and Request Dataset Access

**Required for:** Module 3 (Synthetic Data Generation with Cosmos-Drive-Dreams) - **Optional for notebooks**

### Step-by-Step:

1. **Go to HuggingFace**
   - 🔗 [https://huggingface.co/](https://huggingface.co/)
   - Click "Sign Up" (top right)

2. **Create Account**
   - Click "Sign Up"
   - Fill in:
     - Email
     - Username
     - Password
   - Accept terms
   - Click "Sign Up"

3. **Verify Email**
   - Check your email
   - Click verification link
   - Log in to HuggingFace

4. **Request Dataset Access**
   - 🔗 Go to: [Cosmos-Drive-Dreams Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams)
   - Click "Request Access" button
   - Wait for approval (usually within 24 hours)
   - You'll receive an email when approved

5. **Authenticate (Optional)**
   - Install: `pip install huggingface_hub`
   - Run: `huggingface-cli login`
   - Enter your HuggingFace token (found in Settings → Access Tokens)

### What is HuggingFace?
- Platform for sharing ML models and datasets
- Free to create account
- Required to download Cosmos-Drive-Dreams dataset
- Also useful for accessing pre-trained models

---

## Set Up Billing Alerts

**⚠️ IMPORTANT:** Set this up BEFORE starting to avoid surprise costs.

### Step-by-Step:

1. **Open Billing Console**
   - 🔗 [https://console.aws.amazon.com/billing/](https://console.aws.amazon.com/billing/)

2. **Enable Billing Alerts**
   - Click "Billing preferences" in left sidebar
   - Scroll to "Alert preferences"
   - ✅ Check "Receive AWS Free Tier alerts"
   - ✅ Check "Receive CloudWatch billing alerts"
   - Enter your email
   - Click "Save preferences"

3. **Create Billing Alarm**
   - Open CloudWatch Console
   - 🔗 [https://console.aws.amazon.com/cloudwatch/](https://console.aws.amazon.com/cloudwatch/)
   - **Important:** Switch to region `us-east-1`
   - Click "Alarms" → "Billing" in left sidebar
   - Click "Create alarm"

4. **Configure Alarm**
   - **Metric:** EstimatedCharges
   - **Threshold:** $50 (or your preferred limit)
   - **Notification:** Enter your email
   - **Alarm name:** `VLM-Workshop-Billing-Alert`
   - Click "Create alarm"

5. **Confirm Email Subscription**
   - Check your email
   - Click "Confirm subscription" link
   - You'll receive alerts when charges exceed threshold

### Recommended Thresholds:
- **Conservative:** $25
- **Moderate:** $50
- **Generous:** $100

---

## Install FiftyOne (Optional - Can Do Later)

**Required for:** Module 2 (Dataset Preparation)

### Quick Install:

```bash
pip install fiftyone
```

### Verify Installation:

```bash
python -c "import fiftyone as fo; print(f'FiftyOne version: {fo.__version__}')"
```

**Expected output:** `FiftyOne version: 0.x.x`

### Full Documentation:
- 🔗 [FiftyOne Installation Guide](https://docs.voxel51.com/getting_started/install.html)
- 🔗 [FiftyOne Documentation](https://docs.voxel51.com/)

**Note:** You can also install this later with `pip install -r requirements.txt` in the workshop.

---

## Verification Checklist

Run these commands to verify everything is set up:

```bash
# Check AWS CLI
aws --version

# Check Python
python --version

# Check Git
git --version

# Check AWS credentials
aws sts get-caller-identity

# Check AWS region
aws configure get region

# Check Bedrock access (should not error)
aws bedrock list-foundation-models --region us-east-1 --query 'modelSummaries[?contains(modelId, `nova`)].modelId'
```

**All commands should complete without errors.**

---

## 🎯 You're Ready!

### ✅ If all checks passed, choose your path:

**Path A: Notebooks (Recommended - Fastest)**
1. **Decision-Makers:** Run [Quick PoC Notebook](notebooks/quick-poc.ipynb) (30 min, $3-5)
2. **Production Engineers:** Run [Production Pipeline Notebook](notebooks/production-pipeline.ipynb) (2 hrs, $15-25)
3. See [Notebooks README](notebooks/README.md) for detailed comparison

**Path B: Educational Modules (Step-by-Step)**
1. Proceed to [QUICKSTART.md](QUICKSTART.md)
2. Or jump directly to [Module 1](modules/module-1-environment-setup.md)
3. Follow modules 1-6 in sequence

### ❌ If something failed:
1. Check [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
2. Review the specific section above
3. Verify you're in the correct AWS region

---

## 📚 Quick Reference Links

### AWS Consoles:
- [IAM Console](https://console.aws.amazon.com/iam/)
- [Bedrock Console](https://console.aws.amazon.com/bedrock/)
- [S3 Console](https://s3.console.aws.amazon.com/s3/)
- [SageMaker Console](https://console.aws.amazon.com/sagemaker/)
- [CloudWatch Console](https://console.aws.amazon.com/cloudwatch/)
- [Billing Dashboard](https://console.aws.amazon.com/billing/)

### External Services:
- [NVIDIA NGC](https://ngc.nvidia.com/)
- [FiftyOne Docs](https://docs.voxel51.com/)
- [Hugging Face Hub](https://huggingface.co/models)

### Workshop Resources:
- [Troubleshooting Guide](docs/TROUBLESHOOTING.md)
- [FAQ](docs/FAQ.md)
- [Glossary](docs/GLOSSARY.md)

---

## ⏱️ Time Estimate

- AWS account creation: 10 minutes
- Install prerequisites: 5 minutes
- IAM user and credentials: 10 minutes
- Bedrock access request: 5 minutes
- HuggingFace account creation: 5 minutes
- Billing alerts: 5 minutes
- **Total: 30-45 minutes**

---

## 💰 Cost Estimate

**Setup costs:** $0 (everything is free)

**Workshop costs:** $3-75 (varies by path)
- Quick PoC Notebook: $3-5
- Production Pipeline Notebook: $15-25
- Full Educational Modules: $25-75

---

**Next:** [Quick Start Guide](QUICKSTART.md) →
