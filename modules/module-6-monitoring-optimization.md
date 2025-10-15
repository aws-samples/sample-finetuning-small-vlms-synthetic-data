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
from sagemaker.workflow.parameters import ParameterString
from sagemaker.processing import ScriptProcessor
from sagemaker.pytorch import PyTorch
from sagemaker.inputs import TrainingInput
import boto3

# Get AWS account details
sts = boto3.client('sts')
account_id = sts.get_caller_identity()['Account']
region = boto3.Session().region_name

def create_retraining_pipeline(
    role,
    bucket_name,
    captured_data_prefix='model-monitor/data-capture',
    training_data_prefix='retraining/data'
):
    """
    Create a complete retraining pipeline for continuous model improvement.
    
    Args:
        role: IAM role ARN with necessary permissions
        bucket_name: S3 bucket for data and artifacts
        captured_data_prefix: S3 prefix where captured inference data is stored
        training_data_prefix: S3 prefix for processed training data
    
    Returns:
        Pipeline object
    """
    
    # Pipeline parameters (can be overridden at execution time)
    input_data_uri = ParameterString(
        name="InputDataUri",
        default_value=f"s3://{bucket_name}/{captured_data_prefix}"
    )
    
    model_approval_status = ParameterString(
        name="ModelApprovalStatus",
        default_value="PendingManualApproval"
    )
    
    # Step 1: Data Processing - Convert captured data to training format
    script_processor = ScriptProcessor(
        role=role,
        image_uri=f"763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:2.0.0-cpu-py310",
        instance_type='ml.m5.xlarge',
        instance_count=1,
        base_job_name='vlm-data-processing',
        command=['python3']
    )
    
    from sagemaker.processing import ProcessingInput, ProcessingOutput
    
    processing_step = ProcessingStep(
        name="ProcessCapturedData",
        processor=script_processor,
        code='code-examples/module_6/process_captured_data.py',
        inputs=[
            ProcessingInput(
                source=input_data_uri,
                destination='/opt/ml/processing/input'
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name='training_data',
                source='/opt/ml/processing/output/train',
                destination=f"s3://{bucket_name}/{training_data_prefix}/train"
            ),
            ProcessingOutput(
                output_name='validation_data',
                source='/opt/ml/processing/output/val',
                destination=f"s3://{bucket_name}/{training_data_prefix}/val"
            )
        ]
    )
    
    # Step 2: Model Training
    estimator = PyTorch(
        entry_point='train.py',
        source_dir='code-examples/module_4',
        role=role,
        framework_version='2.0.0',
        py_version='py310',
        instance_type='ml.g4dn.xlarge',
        instance_count=1,
        hyperparameters={
            'epochs': 5,
            'batch_size': 16,
            'learning_rate': 2e-5,
            'model_name': 'google/vit-base-patch16-224'
        },
        base_job_name='vlm-retraining'
    )
    
    training_step = TrainingStep(
        name="RetrainModel",
        estimator=estimator,
        inputs={
            "training": TrainingInput(
                s3_data=processing_step.properties.ProcessingOutputConfig.Outputs[
                    "training_data"
                ].S3Output.S3Uri,
                content_type="application/x-image"
            ),
            "validation": TrainingInput(
                s3_data=processing_step.properties.ProcessingOutputConfig.Outputs[
                    "validation_data"
                ].S3Output.S3Uri,
                content_type="application/x-image"
            )
        }
    )
    
    # Step 3: Model Evaluation (optional but recommended)
    from sagemaker.workflow.properties import PropertyFile
    from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
    from sagemaker.workflow.condition_step import ConditionStep
    from sagemaker.workflow.functions import JsonGet
    
    evaluation_processor = ScriptProcessor(
        role=role,
        image_uri=f"763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-inference:2.0.0-cpu-py310",
        instance_type='ml.m5.xlarge',
        instance_count=1,
        base_job_name='vlm-model-evaluation',
        command=['python3']
    )
    
    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json"
    )
    
    evaluation_step = ProcessingStep(
        name="EvaluateModel",
        processor=evaluation_processor,
        code='code-examples/module_6/evaluate_model.py',
        inputs=[
            ProcessingInput(
                source=training_step.properties.ModelArtifacts.S3ModelArtifacts,
                destination='/opt/ml/processing/model'
            ),
            ProcessingInput(
                source=processing_step.properties.ProcessingOutputConfig.Outputs[
                    "validation_data"
                ].S3Output.S3Uri,
                destination='/opt/ml/processing/test'
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name='evaluation',
                source='/opt/ml/processing/evaluation',
                destination=f"s3://{bucket_name}/retraining/evaluation"
            )
        ],
        property_files=[evaluation_report]
    )
    
    # Step 4: Model Registration (conditional on evaluation)
    from sagemaker.model_metrics import MetricsSource, ModelMetrics
    from sagemaker.workflow.step_collections import RegisterModel
    
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=f"s3://{bucket_name}/retraining/evaluation/evaluation.json",
            content_type="application/json"
        )
    )
    
    register_step = RegisterModel(
        name="RegisterModel",
        estimator=estimator,
        model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["application/x-image"],
        response_types=["application/json"],
        inference_instances=["ml.g4dn.xlarge"],
        transform_instances=["ml.g4dn.xlarge"],
        model_package_group_name="VLMModelPackageGroup",
        approval_status=model_approval_status,
        model_metrics=model_metrics
    )
    
    # Condition: Only register if accuracy >= 0.85
    accuracy_condition = ConditionGreaterThanOrEqualTo(
        left=JsonGet(
            step_name=evaluation_step.name,
            property_file=evaluation_report,
            json_path="metrics.accuracy"
        ),
        right=0.85
    )
    
    condition_step = ConditionStep(
        name="CheckAccuracy",
        conditions=[accuracy_condition],
        if_steps=[register_step],
        else_steps=[]  # Do nothing if accuracy is too low
    )
    
    # Create pipeline
    pipeline = Pipeline(
        name="VLMRetrainingPipeline",
        parameters=[
            input_data_uri,
            model_approval_status
        ],
        steps=[
            processing_step,
            training_step,
            evaluation_step,
            condition_step
        ],
        sagemaker_session=None  # Uses default session
    )
    
    return pipeline

# Create and deploy pipeline
pipeline = create_retraining_pipeline(
    role=role,
    bucket_name=bucket
)

# Register pipeline
pipeline.upsert(role_arn=role)
print(f"✅ Pipeline created: {pipeline.name}")

# Start execution
execution = pipeline.start()
print(f"✅ Execution started: {execution.arn}")

# Wait for completion (optional)
execution.wait()
print(f"✅ Execution completed with status: {execution.describe()['PipelineExecutionStatus']}")
```

> **Note:** This pipeline requires additional helper scripts:
> - `code-examples/module_6/process_captured_data.py` - Converts captured data to training format
> - `code-examples/module_6/evaluate_model.py` - Evaluates model performance
> 
> These are included in the Module 6 code examples.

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
