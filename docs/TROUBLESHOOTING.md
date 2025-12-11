# Troubleshooting Guide

This guide covers common issues you may encounter while completing the VLM fine-tuning workshop.

---

## 🔧 Environment Setup Issues

### Issue: AWS credentials not configured
**Error:** `Unable to locate credentials`

**Solution:**
```bash
# Configure AWS credentials
aws configure

# Or set environment variables
export AWS_ACCESS_KEY_ID=your_key_id
export AWS_SECRET_ACCESS_KEY=your_secret_key
export AWS_DEFAULT_REGION=us-east-1
```

**Verify:**
```bash
aws sts get-caller-identity
```

---

### Issue: Python version incompatibility
**Error:** `Python 3.9 or higher required`

**Solution:**
```bash
# Check Python version
python --version

# Install Python 3.9+ if needed
# On Windows: Download from python.org
# On Mac: brew install python@3.10
# On Linux: sudo apt install python3.10
```

---

### Issue: Package installation fails
**Error:** `ERROR: Could not find a version that satisfies the requirement...`

**Solution:**
```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

# If specific package fails, try:
pip install package-name --no-cache-dir
```

---

## 🖼️ Sample Data Generation Issues

### Issue: PIL/Pillow not found
**Error:** `No module named 'PIL'`

**Solution:**
```bash
pip install Pillow
```

---

### Issue: Font not found when generating images
**Error:** `OSError: cannot open resource`

**Solution:**
The script will fall back to default font automatically. This is expected behavior.

---

### Issue: Sample images not generated
**Error:** No error, but images directory is empty

**Solution:**
```bash
# Run the generator script
python scripts/generate_sample_images.py

# Check output
ls sample-data/images/train/
ls sample-data/images/val/
ls sample-data/images/test/
```

---

## 🤖 Training Issues

### Issue: Out of memory during training
**Error:** `CUDA out of memory` or `RuntimeError: [enforce fail at...]`

**Solution:**
```bash
# Reduce batch size or increase gradient accumulation
python code-examples/module_4/train_qwen_vl.py \
    --train_file data/train.json \
    --eval_file data/val.json \
    --image_root data \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --compute_dtype fp16 \
    --attn_implementation eager
```

---

### Issue: Training script can't find data
**Error:** `FileNotFoundError: [Errno 2] No such file or directory`

**Solution:**
```bash
# Verify data structure
ls sample-data/images/train/
ls sample-data/annotations/train.json

# Generate sample data if missing
python scripts/generate_sample_images.py

# Check paths in command
python code-examples/module_4/train_qwen_vl.py \
    --train_file data/train.json \
    --image_root data
```

---

### Issue: Model download fails
**Error:** `HTTPError: 403 Client Error: Forbidden`

**Solution:**
```bash
# Set Hugging Face token if needed
export HF_TOKEN=your_token_here

# Or login
huggingface-cli login

# Try with a different Qwen model
python code-examples/module_4/train_qwen_vl.py \
    --model_name Qwen/Qwen2-VL-7B-Instruct \
    --train_file data/train.json \
    --image_root data
```

---

### Issue: Training is very slow
**Symptom:** Training takes hours on CPU

**Solution:**
- This is expected on CPU
- Use smaller dataset for testing: `--max_samples 10`
- Use fewer epochs: `--epochs 2`
- Use SageMaker with GPU instances for production

---

## 🏷️ Auto-Labeling Issues

### Issue: Bedrock access denied
**Error:** `AccessDeniedException: User is not authorized to perform: bedrock:InvokeModel`

**Solution:**
1. Go to AWS Bedrock console
2. Click "Model access" in left sidebar
3. Request access to Amazon Nova Pro
4. Wait for approval (usually instant)
5. Verify IAM role has `bedrock:InvokeModel` permission

---

### Issue: Model not ready
**Error:** `ModelNotReadyException: The model is not ready`

**Solution:**
- Ensure you have access to Nova Pro in your region
- Nova Pro is available in: us-east-1, us-west-2, eu-west-1
- Try a different region:
```python
labeler = NovaProLabeler(region_name='us-west-2')
```

---

### Issue: Rate limiting
**Error:** `ThrottlingException: Rate exceeded`

**Solution:**
The script automatically retries. If persistent:
```python
# Increase retry delay
labeler = NovaProLabeler(
    region_name='us-east-1',
    retry_delay=5  # Increase from 2 to 5 seconds
)
```

Or request quota increase in AWS Service Quotas console.

---

### Issue: Unexpected costs
**Symptom:** Higher than expected AWS bill

**Solution:**
```python
# Test with small sample first
dataset = auto_label_dataset(
    dataset_name="test",
    max_samples=10  # Start small
)

# Check cost estimate
cost_info = labeler.get_cost_estimate()
print(f"Estimated cost: ${cost_info['estimated_cost_usd']:.4f}")
```

Set up billing alarms in AWS:
```bash
aws cloudwatch put-metric-alarm \
    --alarm-name "BillingAlarm" \
    --alarm-description "Alert when charges exceed $10" \
    --metric-name EstimatedCharges \
    --namespace AWS/Billing \
    --statistic Maximum \
    --period 21600 \
    --evaluation-periods 1 \
    --threshold 10 \
    --comparison-operator GreaterThanThreshold
```

---

## ☁️ SageMaker Issues

### Issue: Training job fails to start
**Error:** `ResourceLimitExceeded` or `InsufficientInstanceCapacity`

**Solution:**
```python
# Use a different instance type
estimator = PyTorch(
    instance_type='ml.g4dn.xlarge',  # Try ml.g4dn.2xlarge
    # ... other params
)

# Or use spot instances
estimator = PyTorch(
    use_spot_instances=True,
    max_wait=7200,
    # ... other params
)
```

---

### Issue: Can't access training logs
**Error:** Logs not appearing in CloudWatch

**Solution:**
```python
# Check training job status
estimator.latest_training_job.describe()

# View logs directly
estimator.latest_training_job.logs()
```

---

### Issue: S3 access denied
**Error:** `An error occurred (AccessDenied) when calling the PutObject operation`

**Solution:**
1. Check IAM role has S3 permissions
2. Verify bucket name is correct
3. Check bucket policy allows SageMaker access

```bash
# Test S3 access
aws s3 ls s3://your-bucket-name/
```

---

## 📊 FiftyOne Issues

### Issue: FiftyOne app won't launch
**Error:** `Address already in use` or `Connection refused`

**Solution:**
```python
# Use a different port
session = fo.launch_app(dataset, port=5152)

# Or for remote access
session = fo.launch_app(dataset, remote=True)
```

---

### Issue: Dataset not found
**Error:** `ValueError: Dataset 'vlm_dataset' not found`

**Solution:**
```python
# List available datasets
print(fo.list_datasets())

# Create dataset if missing
dataset = fo.Dataset("vlm_dataset")
dataset.persistent = True
```

---

## 🔐 IAM and Security Issues

### Issue: IAM role doesn't have required permissions
**Error:** Various access denied errors

**Solution:**
```bash
# Use the provided IAM policy
aws iam create-policy \
    --policy-name VLM-Workshop-Policy \
    --policy-document file://config/iam-sagemaker-execution-policy.json

# Attach to your role
aws iam attach-role-policy \
    --role-name YourRoleName \
    --policy-arn arn:aws:iam::ACCOUNT_ID:policy/VLM-Workshop-Policy
```

---

### Issue: Can't create S3 bucket
**Error:** `BucketAlreadyExists` or `InvalidBucketName`

**Solution:**
```bash
# Use a unique name with your account ID
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
aws s3 mb s3://vlm-workshop-${AWS_ACCOUNT_ID}
```

---

## 💻 General Issues

### Issue: Command not found
**Error:** `command not found: python` or `aws: command not found`

**Solution:**
```bash
# For Python
# Windows: Add Python to PATH
# Mac/Linux: Use python3 instead of python

# For AWS CLI
pip install awscli
# Or: https://aws.amazon.com/cli/
```

---

### Issue: Import errors
**Error:** `ModuleNotFoundError: No module named 'transformers'`

**Solution:**
```bash
# Install all requirements
pip install -r requirements.txt

# Or install specific package
pip install transformers torch pytorch-lightning
```

---

## 🆘 Getting More Help

If your issue isn't covered here:

1. **Check module-specific troubleshooting:**
   - Each module has a troubleshooting section
   - Look for your specific error message

2. **Check CloudWatch Logs:**
   - For SageMaker: Check training job logs
   - For Lambda: Check function logs
   - For Bedrock: Check API call logs

3. **Enable debug logging:**
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

4. **Check AWS Service Health:**
   - https://status.aws.amazon.com/

5. **Review documentation:**
   - `docs/FAQ.md` - Frequently asked questions
   - `docs/GLOSSARY.md` - Term definitions
   - Module-specific docs in `modules/`

6. **Open an issue:**
   - Include error messages
   - Include steps to reproduce
   - Include your environment (OS, Python version, AWS region)

---

## 📋 Debug Checklist

When troubleshooting, check:

- [ ] Python version is 3.9+
- [ ] All requirements installed
- [ ] AWS credentials configured
- [ ] Correct AWS region selected
- [ ] IAM permissions are correct
- [ ] S3 bucket exists and is accessible
- [ ] Sample data generated
- [ ] Paths are correct (use absolute paths if needed)
- [ ] Sufficient disk space
- [ ] Internet connection stable
- [ ] No firewall blocking AWS services

---

## 💡 Pro Tips

1. **Start small:** Test with 2-3 images before running on full dataset
2. **Use verbose logging:** Add `--verbose` or set log level to DEBUG
3. **Check costs early:** Monitor AWS billing dashboard daily
4. **Save checkpoints:** Training can be resumed if interrupted
5. **Use spot instances:** Save up to 90% on training costs
6. **Clean up resources:** Delete endpoints and instances when not in use

---

**Still stuck?** Check the FAQ or open an issue with detailed information about your problem.
