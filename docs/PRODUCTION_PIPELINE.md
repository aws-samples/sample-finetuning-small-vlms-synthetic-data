# Production Pipeline Guide

**Target Audience:** Teams moving from PoC to production  
**Time to Implement:** 2-4 hours  
**Prerequisites:** Completed Quick PoC, validated the stack, and run the "WORKSHOP INITIALIZATION" cell in either notebook (or executed `initialize_notebook()` manually) so dependencies and sample data are in place.

---

## Production Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    1. Data Pipeline                         │
│  S3 Raw Data → Processing Job → Validation → S3 Processed  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  2. Training Pipeline                       │
│  Processed Data → Training (with Experiments) → Model       │
│  ├─ Hyperparameter tracking                                 │
│  ├─ Metric logging                                          │
│  ├─ Checkpointing (fault tolerance)                         │
│  └─ Spot instances (cost optimization)                      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   3. Model Registry                         │
│  Model → Registry → Approval Workflow → Approved Model      │
│  ├─ Version control                                         │
│  ├─ Metadata tracking                                       │
│  └─ Approval gates                                          │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  4. Deployment                              │
│  Approved Model → Blue/Green Deploy → Multi-AZ Endpoint     │
│  ├─ Zero-downtime updates                                   │
│  ├─ Traffic shifting (0% → 100%)                            │
│  ├─ Rollback capability                                     │
│  └─ Data capture enabled                                    │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  5. Operations                              │
│  Endpoint → Auto-Scaling + Monitoring + Alerts              │
│  ├─ Auto-scaling (2-10 instances)                           │
│  ├─ Model Monitor (data drift)                              │
│  ├─ CloudWatch (metrics & logs)                             │
│  └─ SNS alerts (on issues)                                  │
└─────────────────────────────────────────────────────────────┘
```

---

## Implementation Guide

### 1. Data Pipeline

> **Run it fast:** Execute Section 2 in `notebooks/production-pipeline.ipynb` (after initialization). The notebook calls the `code-examples/module_2/validate_dataset.py` script with the correct image URI and S3 paths inferred from your configuration.

**Purpose:** Automated data validation and preparation

**Key Components:**
- SageMaker Processing Job for validation
- Data quality checks (missing labels, class imbalance)
- Automated splitting (train/val/test)
- Output validation reports

**Code Example:**
```python
from sagemaker.processing import ScriptProcessor

processor = ScriptProcessor(
    role=role,
    image_uri='pytorch-training:2.0.0-cpu',
    instance_type='ml.m5.xlarge'
)

processor.run(
    code='validate_data.py',
    inputs=[ProcessingInput(source='s3://bucket/raw')],
    outputs=[ProcessingOutput(destination='s3://bucket/processed')]
)
```

**Outputs:**
- Validated dataset in S3
- Validation report (JSON)
- Data quality metrics

---

### 2. Training Pipeline

> **Run it fast:** Section 3 of `notebooks/production-pipeline.ipynb` provisions the estimator, logs hyperparameters to SageMaker Experiments, and starts the `fit()` job using the processed dataset produced in the previous step.

**Purpose:** Reproducible training with experiment tracking

**Key Components:**
- SageMaker Experiments for tracking
- Hyperparameter logging
- Metric capture (loss, accuracy)
- Checkpointing for fault tolerance
- Spot instances for cost savings

**Code Example:**
```python
from sagemaker.experiments.run import Run

with Run(experiment_name='vlm-production', run_name=f'run-{timestamp}') as run:
    # Log hyperparameters
    run.log_parameters(hyperparameters)
    
    # Train
    estimator.fit(inputs={'train': train_data, 'val': val_data})
    
    # Log artifacts
    run.log_artifact(name='model', value=estimator.model_data)
```

**Outputs:**
- Trained model artifact (S3)
- Training metrics (CloudWatch)
- Experiment metadata (SageMaker Experiments)
- Checkpoints (for resume)

---

### 3. Model Registry

> **Run it fast:** Section 4 of the production notebook registers the trained model to a package group and leaves the approval status as `PendingManualApproval` for downstream workflows.

**Purpose:** Version control and approval workflow

**Key Components:**
- Model Package Group (collection of versions)
- Approval status (Pending/Approved/Rejected)
- Model metadata (metrics, hyperparameters)
- Lineage tracking (data → model)

**Code Example:**
```python
# Register model
model_package = estimator.register(
    model_package_group_name='vlm-models',
    approval_status='PendingManualApproval',
    inference_instances=['ml.g4dn.xlarge'],
    description='VLM v1.2.3'
)

# Approve (manual or automated)
sagemaker_client.update_model_package(
    ModelPackageArn=model_package_arn,
    ModelApprovalStatus='Approved'
)
```

**Outputs:**
- Model version in registry
- Approval workflow triggered
- Model metadata stored

---

### 4. Deployment & Blue/Green Updates

> **Run it fast:** Section 5 deploys a multi-instance endpoint (with data capture enabled) and demonstrates how to script traffic shifting for blue/green deploys.

**Purpose:** Zero-downtime model updates

**Key Components:**
- Blue variant (current production)
- Green variant (new version)
- Traffic shifting (gradual rollout)
- Rollback capability

**Code Example:**
```python
# Deploy with data capture
predictor = model.deploy(
    initial_instance_count=2,
    instance_type='ml.g4dn.xlarge',
    endpoint_name='vlm-prod',
    data_capture_config=DataCaptureConfig(enable_capture=True)
)

# Update endpoint with new variant (green)
predictor.update_endpoint(
    production_variants=[
        {'VariantName': 'blue', 'InitialWeight': 90},
        {'VariantName': 'green', 'InitialWeight': 10}  # 10% traffic
    ]
)

# Gradually shift: 10% → 50% → 100%
```

**Outputs:**
- Multi-variant endpoint
- Traffic distribution control
- Captured inference data

---

### 5. Auto-Scaling Configuration

> **Run it fast:** Section 6 shows how to register an auto-scaling target, attach a target-tracking policy, and configure CloudWatch alarms and SNS notifications.

**Purpose:** Handle variable load efficiently

**Key Components:**
- Target tracking policy (GPU utilization)
- Min/max instance counts
- Scale-in/out cooldowns
- Cost optimization
- HyperPod Monitoring for unified observability

**Code Example:**
```python
autoscaling_client = boto3.client('application-autoscaling')

# Register target
autoscaling_client.register_scalable_target(
    ServiceNamespace='sagemaker',
    ResourceId=f'endpoint/{endpoint_name}/variant/AllTraffic',
    ScalableDimension='sagemaker:variant:DesiredInstanceCount',
    MinCapacity=2,
    MaxCapacity=10
)

# Create policy
autoscaling_client.put_scaling_policy(
    PolicyName='vlm-scaling',
    PolicyType='TargetTrackingScaling',
    TargetTrackingScalingPolicyConfiguration={
        'TargetValue': 70.0,  # 70% utilization
        'PredefinedMetricType': 'SageMakerVariantInvocationsPerInstance'
    }
)
```

**Outputs:**
- Auto-scaling enabled
- Cost-optimized capacity
- Performance maintained

---

### 6. Monitoring Setup

**Purpose:** Detect issues before they impact users

**Key Components:**
- Model Monitor (data drift detection)
- CloudWatch metrics (latency, errors)
- CloudWatch alarms (thresholds)
- SNS notifications (alerts)

**Code Example:**
```python
from sagemaker.model_monitor import DefaultModelMonitor

# Create monitor
monitor = DefaultModelMonitor(role=role)

# Create baseline
monitor.suggest_baseline(
    baseline_dataset='s3://bucket/baseline',
    output_s3_uri='s3://bucket/monitor/baseline'
)

# Schedule monitoring (hourly)
monitor.create_monitoring_schedule(
    endpoint_input=endpoint_name,
    schedule_cron_expression='cron(0 * ? * * *)'
)

# Create CloudWatch alarm
cloudwatch.put_metric_alarm(
    AlarmName='VLM-Accuracy-Drop',
    MetricName='ModelAccuracy',
    Threshold=85.0,
    ComparisonOperator='LessThanThreshold',
    AlarmActions=[sns_topic_arn]
)
```

**Outputs:**
- Hourly monitoring reports
- Data drift detection
- Automated alerts

---

## Production Checklist

### Before Deployment:
- [ ] Data pipeline validated
- [ ] Training reproducible (experiments tracked)
- [ ] Model registered and approved
- [ ] Endpoint tested (latency, accuracy)
- [ ] Auto-scaling configured
- [ ] Monitoring enabled
- [ ] Alarms configured
- [ ] Rollback plan documented

### After Deployment:
- [ ] Monitor CloudWatch dashboards
- [ ] Review Model Monitor reports
- [ ] Track costs (billing dashboard)
- [ ] Document model performance
- [ ] Plan retraining schedule

---

## Cost Optimization

### Training:
- ✅ Use spot instances (70% savings)
- ✅ Enable checkpointing (resume on interruption)
- ✅ Right-size instances (don't over-provision)
- ✅ Use managed spot training

### Deployment:
- ✅ Auto-scaling (scale down when idle)
- ✅ Multi-model endpoints (share instances)
- ✅ Serverless inference (for low traffic)
- ✅ Reserved instances (for predictable load)

### Storage:
- ✅ S3 lifecycle policies (delete old data)
- ✅ Intelligent-Tiering (automatic cost optimization)
- ✅ Compress model artifacts

---

## Scaling to HyperPod

When you need 100+ GPUs:

### HyperPod Benefits:
- Multi-node training (data parallel)
- Fault-tolerant (auto-recovery)
- Cost-effective (spot instances)
- Managed infrastructure

### When to Use:
- Dataset > 50K images
- Training time > 4 hours on single GPU
- Need faster iteration
- Production scale

### Setup:
```python
from sagemaker.hyperpod import HyperPodCluster

cluster = HyperPodCluster(
    cluster_name='vlm-hyperpod',
    instance_groups=[{
        'InstanceType': 'ml.p4d.24xlarge',  # 8x A100
        'InstanceCount': 4  # 32 GPUs total
    }]
)

# Train on HyperPod
estimator = PyTorch(
    instance_type='ml.p4d.24xlarge',
    instance_count=4,
    distribution={'pytorchddp': {'enabled': True}}
)
```

**Cost Comparison:**
- 1x ml.g4dn.xlarge: 20 hours, $15
- 4x ml.p4d.24xlarge: 50 minutes, $109
- **Use HyperPod when:** Time-to-market > cost savings

---

## Next Steps

1. **Implement data pipeline** - Start with Module 2 code
2. **Set up experiments** - Track all training runs
3. **Create model registry** - Version control
4. **Deploy with monitoring** - Full observability
5. **Optimize costs** - Auto-scaling + spot instances
6. **Plan for scale** - HyperPod when needed

---

## Resources

- **Code:** `code-examples/` directory
- **Modules:** `modules/module-*.md`
- **Quick PoC:** `notebooks/quick-poc.ipynb`
- **Troubleshooting:** `docs/TROUBLESHOOTING.md`
- **AWS Docs:** [SageMaker MLOps](https://docs.aws.amazon.com/sagemaker/latest/dg/mlops.html)
