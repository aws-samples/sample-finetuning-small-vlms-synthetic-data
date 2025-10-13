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
- Deployed model endpoint
- CloudWatch access

## Step 1: Set Up Model Monitor

```python
from sagemaker.model_monitor import DataCaptureConfig, ModelMonitor
from sagemaker.model_monitor.dataset_format import DatasetFormat

# Configure data capture
data_capture_config = DataCaptureConfig(
    enable_capture=True,
    sampling_percentage=100,
    destination_s3_uri=f"s3://vlm-workshop-{ACCOUNT_ID}/model-monitor"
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
    baseline_dataset=f"s3://vlm-workshop-{ACCOUNT_ID}/training/baseline",
    dataset_format=DatasetFormat.csv,
    output_s3_uri=f"s3://vlm-workshop-{ACCOUNT_ID}/model-monitor/baseline"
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

```python
import boto3

cloudwatch = boto3.client('cloudwatch')

# Accuracy alert
cloudwatch.put_metric_alarm(
    AlarmName='VLMAccuracyDrop',
    MetricName='ModelAccuracy',
    Namespace='AWS/SageMaker',
    Statistic='Average',
    Period=300,
    EvaluationPeriods=2,
    Threshold=0.85,
    ComparisonOperator='LessThanThreshold',
    AlarmActions=[sns_topic_arn]
)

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
    AlarmActions=[sns_topic_arn]
)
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
