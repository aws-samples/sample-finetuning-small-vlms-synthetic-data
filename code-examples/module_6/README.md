# Module 6: Monitoring and Optimization - Code Examples

This directory contains reusable scripts for setting up monitoring and alerting for your deployed VLM endpoints.

## Files

### Pipeline Scripts

#### 1. `create_retraining_pipeline.py` ⭐ NEW
Creates a complete SageMaker Pipeline for automated model retraining.

**Usage:**
```bash
python code-examples/module_6/create_retraining_pipeline.py \
    --role-arn arn:aws:iam::123456789012:role/SageMakerRole \
    --bucket my-bucket \
    --accuracy-threshold 0.85 \
    --create \
    --start
```

**Features:**
- Data processing step (converts captured data to training format)
- Training step (retrains model on new data)
- Evaluation step (measures model performance)
- Conditional registration (only registers if accuracy >= threshold)
- Parameterized for flexibility

#### 2. `process_captured_data.py`
Helper script for pipeline: processes captured inference data into training format.

**Features:**
- Parses Model Monitor captured data
- Creates train/val split
- Generates COCO-format annotations
- Used automatically by retraining pipeline

#### 3. `evaluate_model.py`
Helper script for pipeline: evaluates model and generates metrics.

**Features:**
- Extracts model artifacts
- Runs evaluation on test data
- Generates metrics in SageMaker format
- Used for conditional model registration

---

### Monitoring Scripts

### 4. `setup_monitoring.py`
Sets up SageMaker Model Monitor with data capture and baseline creation.

**Usage:**
```bash
python code-examples/module_6/setup_monitoring.py \
    --endpoint-name vlm-endpoint \
    --role-arn arn:aws:iam::123456789012:role/SageMakerRole \
    --baseline-dataset s3://my-bucket/baseline-data/
```

**Features:**
- Creates Model Monitor instance
- Configures data capture
- Creates baseline from dataset (optional)
- Schedules hourly monitoring
- Enables CloudWatch metrics

---

### 5. `setup_alarms.py`
Creates CloudWatch alarms and SNS notifications for model monitoring.

**Usage:**
```bash
python code-examples/module_6/setup_alarms.py \
    --endpoint-name vlm-endpoint \
    --email your-email@example.com \
    --accuracy-threshold 0.85 \
    --latency-threshold 1000 \
    --billing-threshold 50.0
```

**Features:**
- Creates SNS topic for alerts
- Subscribes email addresses
- Creates accuracy alarm (requires custom metrics)
- Creates latency alarm (SageMaker native)
- Creates high traffic alarm
- Creates billing alarm (in us-east-1)

**Alarms Created:**
- `VLM-Accuracy-{endpoint}` - Alerts when accuracy drops
- `VLM-Latency-{endpoint}` - Alerts when latency is high
- `VLM-HighTraffic-{endpoint}` - Alerts on traffic spikes
- `VLM-BillingAlert` - Alerts when costs exceed threshold

---

### 6. `publish_metrics.py`
Publishes custom metrics to CloudWatch for alarm triggers.

**Usage:**

**Single metric:**
```bash
# Publish accuracy
python code-examples/module_6/publish_metrics.py \
    --endpoint-name vlm-endpoint \
    --accuracy 0.92

# Publish inference metrics
python code-examples/module_6/publish_metrics.py \
    --endpoint-name vlm-endpoint \
    --predictions 150 \
    --errors 2 \
    --latency 75.5
```

**Simulation (for testing alarms):**
```bash
python code-examples/module_6/publish_metrics.py \
    --endpoint-name vlm-endpoint \
    --simulate \
    --duration 300
```

**Features:**
- Publishes model accuracy metric
- Publishes inference metrics (predictions, errors, latency)
- Publishes data quality metrics (drift scores)
- Simulation mode for testing alarms

---

## Complete Workflow

### Monitoring Workflow

#### Step 1: Deploy Endpoint (Module 5)
```bash
# Ensure endpoint is deployed with data capture enabled
# See Module 5 code examples
```

#### Step 2: Set Up Monitoring
```bash
python code-examples/module_6/setup_monitoring.py \
    --endpoint-name my-vlm-endpoint \
    --role-arn arn:aws:iam::123456789012:role/SageMakerRole
```

#### Step 3: Configure Alarms
```bash
python code-examples/module_6/setup_alarms.py \
    --endpoint-name my-vlm-endpoint \
    --email alerts@example.com \
    --email team@example.com
```

#### Step 4: Publish Metrics
```bash
# After running inference tests
python code-examples/module_6/publish_metrics.py \
    --endpoint-name my-vlm-endpoint \
    --accuracy 0.89 \
    --predictions 1000 \
    --errors 5
```

#### Step 5: Test Alarms (Optional)
```bash
# Simulate metrics to test alarm configuration
python code-examples/module_6/publish_metrics.py \
    --endpoint-name my-vlm-endpoint \
    --simulate \
    --duration 300
```

---

### Retraining Pipeline Workflow

#### Step 1: Create Pipeline
```bash
python code-examples/module_6/create_retraining_pipeline.py \
    --role-arn arn:aws:iam::123456789012:role/SageMakerRole \
    --bucket my-bucket \
    --accuracy-threshold 0.85 \
    --create
```

#### Step 2: Start Pipeline Execution
```bash
python code-examples/module_6/create_retraining_pipeline.py \
    --role-arn arn:aws:iam::123456789012:role/SageMakerRole \
    --bucket my-bucket \
    --start
```

#### Step 3: Monitor Execution
View pipeline execution in SageMaker console:
```
https://console.aws.amazon.com/sagemaker/home#/pipelines
```

---

## Integration with Notebooks

These scripts can be called from notebooks:

```python
import subprocess
import sys

# Set up monitoring
subprocess.run([
    sys.executable,
    'code-examples/module_6/setup_monitoring.py',
    '--endpoint-name', endpoint_name,
    '--role-arn', role
])

# Set up alarms
subprocess.run([
    sys.executable,
    'code-examples/module_6/setup_alarms.py',
    '--endpoint-name', endpoint_name,
    '--email', 'your-email@example.com'
])
```

Or import functions directly:

```python
import sys
sys.path.insert(0, 'code-examples')

from module_6.setup_monitoring import setup_model_monitor
from module_6.publish_metrics import publish_model_accuracy

# Use the functions
config = setup_model_monitor(
    endpoint_name='my-endpoint',
    role_arn=role
)

publish_model_accuracy(
    endpoint_name='my-endpoint',
    accuracy=0.92
)
```

---

## Requirements

These scripts use standard AWS SDK (boto3) and SageMaker SDK:

```bash
pip install boto3 sagemaker
```

Or install all workshop requirements:

```bash
pip install -r requirements.txt
```

---

## Cleanup

To remove monitoring resources:

```python
import boto3

sagemaker = boto3.client('sagemaker')
cloudwatch = boto3.client('cloudwatch')
sns = boto3.client('sns')

# Delete monitoring schedule
sagemaker.delete_monitoring_schedule(
    MonitoringScheduleName='my-endpoint-monitor'
)

# Delete alarms
cloudwatch.delete_alarms(
    AlarmNames=[
        'VLM-Accuracy-my-endpoint',
        'VLM-Latency-my-endpoint',
        'VLM-HighTraffic-my-endpoint',
        'VLM-BillingAlert'
    ]
)

# Delete SNS topic (optional)
sns.delete_topic(TopicArn='arn:aws:sns:region:account:VLMModelAlerts')
```

---

## Cost Considerations

- **Model Monitor:** ~$0.50/hour when running (only during scheduled runs)
- **CloudWatch Alarms:** $0.10/month per alarm
- **SNS:** $0.50/month + $0.06 per 100k emails
- **Data Capture Storage:** S3 standard rates

**Total estimated cost:** ~$1-5/month for monitoring setup

---

## Troubleshooting

### Alarm not triggering
- **Check metrics are being published:** View in CloudWatch console
- **Check evaluation period:** Alarms need 2+ periods of data
- **Check SNS subscription:** Confirm email subscription
- **Check threshold values:** May need adjustment based on your model

### Model Monitor not running
- **Check IAM permissions:** Role needs SageMaker, S3, CloudWatch access
- **Check schedule:** May need to wait for next cron trigger
- **Check baseline:** Ensure baseline creation completed successfully
- **Check logs:** View in CloudWatch Logs

### Metrics not appearing
- **Check namespace:** Must match `VLM/CustomMetrics`
- **Check dimensions:** Must include `EndpointName`
- **Check region:** Metrics are region-specific
- **Wait time:** Metrics can take 1-2 minutes to appear

---

## Next Steps

- Review [Module 6 documentation](../../modules/module-6-monitoring-optimization.md)
- See [Troubleshooting Guide](../../docs/TROUBLESHOOTING.md)
- Explore [Production Pipeline](../../docs/PRODUCTION_PIPELINE.md)

---

**Questions?** See [FAQ](../../docs/FAQ.md) or [GitHub Issues](https://github.com/derickgt/finetuning-small-vlms-synthetic-data/issues)
