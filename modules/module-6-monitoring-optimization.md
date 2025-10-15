# Module 6: Monitoring and Optimization

## Overview
In this module, you'll learn how to monitor your deployed VLM's performance and implement continuous improvement practices.

**Time:** 30 minutes  
**Cost:** Minimal (CloudWatch and Model Monitor costs)

## Topics Covered
- Model monitoring setup
- Performance alerts
- Data drift detection
- Continuous improvement pipeline

## Prerequisites
- Completed Modules 1-5
- SageMaker Studio environment initialized (the production notebook shares the same configuration object)
- Endpoint deployed via `notebooks/production-pipeline.ipynb` Section 5 (data capture enabled) and baseline captured for monitoring
- CloudWatch access

> **Tip:** Section 6 of the production notebook provisions auto-scaling, CloudWatch alarms, and SNS topics. Use this module to understand each component in depth or adapt the examples for automation.

## Step 1: Set Up Model Monitor

```python
from sagemaker.model_monitor import DataCaptureConfig, ModelMonitor
from sagemaker.model_monitor.dataset_format import DatasetFormat

# Get account ID
import boto3
sts = boto3.client('sts')
account_id = sts.get_caller_identity()['Account']

# Configure data capture
data_capture_config = DataCaptureConfig(
    enable_capture=True,
    sampling_percentage=100,
    destination_s3_uri=f"s3://vlm-workshop-{account_id}/model-monitor"
)

# Create monitor
monitor = ModelMonitor(
    role=role,
    instance_count=1,
    instance_type='ml.m5.xlarge',
    base_job_name='vlm-monitor'
)

# Create baseline
monitor.suggest_baseline(
    baseline_dataset=f"s3://vlm-workshop-{account_id}/training/baseline",
    dataset_format=DatasetFormat.csv,
    output_s3_uri=f"s3://vlm-workshop-{account_id}/model-monitor/baseline"
)

# Schedule monitoring
monitoring_schedule = monitor.create_monitoring_schedule(
    endpoint_input=predictor.endpoint_name,
    schedule_cron="cron(0 * ? * * *)",  # Hourly
    statistics=monitor.baseline_statistics(),
    constraints=monitor.suggested_constraints()
)
```

## Step 2: Configure Alerts

**First, create an SNS topic for alerts:**

```python
import boto3

sns = boto3.client('sns')
cloudwatch = boto3.client('cloudwatch')

# Create SNS topic for alerts
response = sns.create_topic(Name='VLMModelAlerts')
sns_topic_arn = response['TopicArn']
print(f"SNS Topic ARN: {sns_topic_arn}")

# Subscribe your email to receive alerts
email = input("Enter your email for alerts: ")
sns.subscribe(
    TopicArn=sns_topic_arn,
    Protocol='email',
    Endpoint=email
)
print(f"✓ Subscription request sent to {email}. Check your email and confirm the subscription.")
```

**Publish custom metrics (required for custom alarms):**

```python
# Example: Publish model accuracy metric after testing
def publish_model_accuracy(endpoint_name: str, accuracy: float):
    """Publish custom model accuracy metric to CloudWatch."""
    cloudwatch.put_metric_data(
        Namespace='VLM/CustomMetrics',
        MetricData=[
            {
                'MetricName': 'ModelAccuracy',
                'Value': accuracy,
                'Unit': 'None',
                'Dimensions': [
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    }
                ]
            }
        ]
    )
    print(f"✓ Published accuracy: {accuracy:.2%}")

# Example usage: After running inference tests
test_accuracy = 0.92  # From your test results
publish_model_accuracy(predictor.endpoint_name, test_accuracy)
```

**Then create CloudWatch alarms:**

```python
# Accuracy alert (uses custom metric published above)
cloudwatch.put_metric_alarm(
    AlarmName='VLMAccuracyDrop',
    MetricName='ModelAccuracy',
    Namespace='VLM/CustomMetrics',  # Custom namespace
    Statistic='Average',
    Period=300,
    EvaluationPeriods=2,
    Threshold=0.85,
    ComparisonOperator='LessThanThreshold',
    AlarmActions=[sns_topic_arn],
    AlarmDescription='Alert when model accuracy drops below 85%',
    Dimensions=[
        {
            'Name': 'EndpointName',
            'Value': predictor.endpoint_name
        }
    ]
)
print("✓ Accuracy alarm created")

# Data drift alert
cloudwatch.put_metric_alarm(
    AlarmName='VLMDataDrift',
    MetricName='DataDriftScore',
    Namespace='AWS/SageMaker',
    Statistic='Maximum',
    Period=300,
    EvaluationPeriods=1,
    Threshold=0.3,
    ComparisonOperator='GreaterThanThreshold',
    AlarmActions=[sns_topic_arn],
    AlarmDescription='Alert when data drift score exceeds 0.3'
)
print("✓ Data drift alarm created")

# Billing alarm (optional but recommended)
cloudwatch.put_metric_alarm(
    AlarmName='VLMBillingAlert',
    MetricName='EstimatedCharges',
    Namespace='AWS/Billing',
    Statistic='Maximum',
    Period=21600,  # 6 hours
    EvaluationPeriods=1,
    Threshold=50.0,  # Alert if charges exceed $50
    ComparisonOperator='GreaterThanThreshold',
    AlarmActions=[sns_topic_arn],
    AlarmDescription='Alert when estimated charges exceed $50',
    Dimensions=[{'Name': 'Currency', 'Value': 'USD'}]
)
print("✓ Billing alarm created")
```

## Step 3: Implement Continuous Improvement Pipeline

```python
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

def create_retraining_pipeline():
    # Data collection step
    processing_step = ProcessingStep(
        name="CollectNewData",
        processor=processor,
        inputs=[...],
        outputs=[...]
    )
    
    # Training step
    training_step = TrainingStep(
        name="RetrainModel",
        estimator=estimator,
        inputs={
            "training": processing_step.properties.ProcessingOutputConfig.Outputs[
                "training_data"
            ].S3Output
        }
    )
    
    # Create pipeline
    pipeline = Pipeline(
        name="VLMRetrainingPipeline",
        steps=[processing_step, training_step]
    )
    
    return pipeline

# Create and start pipeline
pipeline = create_retraining_pipeline()
pipeline.upsert(role_arn=role)
execution = pipeline.start()
```

## Validation

```python
# Check monitoring status
monitoring_status = monitor.describe_schedule()
print(f"Monitoring Status: {monitoring_status['MonitoringScheduleStatus']}")

# Verify alerts
alarms = cloudwatch.describe_alarms(
    AlarmNames=['VLMAccuracyDrop', 'VLMDataDrift']
)
for alarm in alarms['MetricAlarms']:
    print(f"Alarm {alarm['AlarmName']}: {alarm['StateValue']}")
```

## Clean Up

```python
# Delete monitoring schedule
monitor.delete_monitoring_schedule()

# Delete CloudWatch alarms
cloudwatch.delete_alarms(
    AlarmNames=['VLMAccuracyDrop', 'VLMDataDrift']
)

# Delete pipeline
pipeline.delete()
```

## Workshop Completion

Congratulations! You've completed all modules. You now have:
- A synthetic data generation pipeline
- An auto-labeling workflow
- A trained and deployed VLM
- A monitoring and improvement system

## Next Steps
- Review cleanup steps in each module
- Implement A/B testing
- Explore multi-model endpoints
- Join the AWS ML community

## Troubleshooting

**Issue:** Monitoring schedule fails
- **Solution:** Check IAM permissions and baseline data

**Issue:** Alerts not triggering
- **Solution:** Verify SNS topic and metric thresholds

**Issue:** Pipeline execution errors
- **Solution:** Review CloudWatch logs for detailed error messages
