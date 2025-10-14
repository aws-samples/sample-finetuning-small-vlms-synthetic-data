# Emergency Cleanup Guide

**⚠️ USE THIS WHEN YOU NEED TO STOP ALL RESOURCES IMMEDIATELY**

This guide helps you quickly stop all AWS resources to prevent unexpected costs.

---

## 🚨 Quick Stop Commands

### 1. Stop SageMaker Endpoints (HIGHEST PRIORITY)

**Endpoints cost money even when idle!**

```bash
# List all endpoints
aws sagemaker list-endpoints --query 'Endpoints[*].[EndpointName,EndpointStatus]' --output table

# Delete specific endpoint
aws sagemaker delete-endpoint --endpoint-name vlm-endpoint

# Delete ALL endpoints (use with caution)
for endpoint in $(aws sagemaker list-endpoints --query 'Endpoints[*].EndpointName' --output text); do
    echo "Deleting endpoint: $endpoint"
    aws sagemaker delete-endpoint --endpoint-name $endpoint
done
```

### 2. Stop EC2 Instances

```bash
# List running instances
aws ec2 describe-instances \
    --filters "Name=instance-state-name,Values=running" \
    --query 'Reservations[*].Instances[*].[InstanceId,Tags[?Key==`Name`].Value|[0],InstanceType]' \
    --output table

# Stop specific instance
aws ec2 terminate-instances --instance-ids i-xxxxxxxxxxxxx

# Stop all instances with "omniverse" or "vlm" in name
aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=*omniverse*,*vlm*" "Name=instance-state-name,Values=running" \
    --query 'Reservations[*].Instances[*].InstanceId' \
    --output text | xargs -r aws ec2 terminate-instances --instance-ids
```

### 3. Stop SageMaker Training Jobs

```bash
# List in-progress training jobs
aws sagemaker list-training-jobs \
    --status-equals InProgress \
    --query 'TrainingJobSummaries[*].[TrainingJobName,TrainingJobStatus]' \
    --output table

# Stop specific training job
aws sagemaker stop-training-job --training-job-name vlm-training-job-xxxxx

# Stop ALL in-progress training jobs
for job in $(aws sagemaker list-training-jobs --status-equals InProgress --query 'TrainingJobSummaries[*].TrainingJobName' --output text); do
    echo "Stopping training job: $job"
    aws sagemaker stop-training-job --training-job-name $job
done
```

### 4. Stop SageMaker Studio

```bash
# List Studio apps
aws sagemaker list-apps \
    --query 'Apps[?Status==`InService`].[DomainId,UserProfileName,AppType,AppName]' \
    --output table

# Delete specific app
aws sagemaker delete-app \
    --domain-id d-xxxxxxxxxxxxx \
    --user-profile-name default-user \
    --app-type JupyterServer \
    --app-name default

# Delete all running apps (use with caution)
aws sagemaker list-apps --query 'Apps[?Status==`InService`]' --output json | \
jq -r '.[] | "\(.DomainId) \(.UserProfileName) \(.AppType) \(.AppName)"' | \
while read domain user type name; do
    echo "Deleting app: $name"
    aws sagemaker delete-app --domain-id $domain --user-profile-name $user --app-type $type --app-name $name
done
```

---

## 📋 Complete Cleanup Checklist

Use this checklist to ensure all resources are stopped:

### Compute Resources:
- [ ] SageMaker endpoints deleted
- [ ] SageMaker endpoint configs deleted
- [ ] SageMaker models deleted
- [ ] EC2 instances terminated
- [ ] SageMaker training jobs stopped
- [ ] SageMaker Studio apps deleted

### Storage (Optional - keeps your data):
- [ ] S3 bucket contents reviewed
- [ ] Large files deleted if not needed
- [ ] Old training data removed

### Monitoring:
- [ ] CloudWatch alarms reviewed
- [ ] SNS topics reviewed
- [ ] Model Monitor schedules stopped

---

## 🔍 Verification Steps

### 1. Check SageMaker Resources

```bash
# Verify no endpoints running
aws sagemaker list-endpoints --query 'Endpoints[?EndpointStatus==`InService`]' --output table

# Verify no training jobs running
aws sagemaker list-training-jobs --status-equals InProgress --output table

# Verify no Studio apps running
aws sagemaker list-apps --query 'Apps[?Status==`InService`]' --output table
```

### 2. Check EC2 Instances

```bash
# Verify no instances running
aws ec2 describe-instances \
    --filters "Name=instance-state-name,Values=running" \
    --query 'Reservations[*].Instances[*].[InstanceId,InstanceType,LaunchTime]' \
    --output table
```

### 3. Check Costs

```bash
# Get current month's estimated charges
aws cloudwatch get-metric-statistics \
    --namespace AWS/Billing \
    --metric-name EstimatedCharges \
    --dimensions Name=Currency,Value=USD \
    --start-time $(date -u -d '1 day ago' +%Y-%m-%dT%H:%M:%S) \
    --end-time $(date -u +%Y-%m-%dT%H:%M:%S) \
    --period 86400 \
    --statistics Maximum \
    --query 'Datapoints[0].Maximum'
```

**Or check in console:**
- 🔗 [AWS Billing Dashboard](https://console.aws.amazon.com/billing/home#/)
- 🔗 [Cost Explorer](https://console.aws.amazon.com/cost-management/home#/cost-explorer)

---

## 🧹 Deep Clean (Complete Resource Removal)

**⚠️ WARNING: This deletes ALL workshop resources including data!**

### Delete Endpoint Resources

```bash
# Get account ID
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)

# Delete all endpoint configs
for config in $(aws sagemaker list-endpoint-configs --query 'EndpointConfigs[*].EndpointConfigName' --output text); do
    echo "Deleting config: $config"
    aws sagemaker delete-endpoint-config --endpoint-config-name $config
done

# Delete all models
for model in $(aws sagemaker list-models --query 'Models[*].ModelName' --output text); do
    echo "Deleting model: $model"
    aws sagemaker delete-model --model-name $model
done
```

### Delete S3 Data

```bash
# List S3 buckets
aws s3 ls | grep vlm-workshop

# Delete specific bucket (CAREFUL!)
aws s3 rb s3://vlm-workshop-${ACCOUNT_ID} --force

# Or delete just training data
aws s3 rm s3://vlm-workshop-${ACCOUNT_ID}/training --recursive
aws s3 rm s3://vlm-workshop-${ACCOUNT_ID}/synthetic_data --recursive
```

### Delete CloudWatch Resources

```bash
# Delete alarms
aws cloudwatch delete-alarms --alarm-names VLMAccuracyDrop VLMDataDrift VLMBillingAlert

# Delete log groups
aws logs delete-log-group --log-group-name /aws/sagemaker/TrainingJobs
aws logs delete-log-group --log-group-name /aws/sagemaker/Endpoints/vlm-endpoint
```

### Delete SageMaker Studio Domain

```bash
# List domains
aws sagemaker list-domains --query 'Domains[*].[DomainId,DomainName]' --output table

# Delete domain (after deleting all apps)
aws sagemaker delete-domain --domain-id d-xxxxxxxxxxxxx --retention-policy HomeEfsFileSystem=Delete
```

---

## 💰 Cost Breakdown by Resource

**Typical hourly costs:**

| Resource | Instance Type | Cost/Hour | Priority |
|----------|--------------|-----------|----------|
| SageMaker Endpoint | ml.g4dn.xlarge | ~$0.75 | 🔴 HIGH |
| EC2 GPU Instance | g4dn.xlarge | ~$0.53 | 🔴 HIGH |
| SageMaker Training | ml.g4dn.xlarge | ~$0.75 | 🟡 MEDIUM |
| SageMaker Studio | ml.t3.medium | ~$0.05 | 🟢 LOW |
| S3 Storage | Standard | ~$0.023/GB/month | 🟢 LOW |

**Priority order for stopping:**
1. 🔴 SageMaker Endpoints (always running)
2. 🔴 EC2 Instances (always running)
3. 🟡 Training Jobs (temporary but expensive)
4. 🟢 Studio Apps (low cost)

---

## 🔧 Automated Cleanup Script

Save this as `emergency_cleanup.sh`:

```bash
#!/bin/bash
set -e

echo "🚨 Emergency Cleanup Starting..."
echo ""

# Stop endpoints
echo "1. Stopping SageMaker Endpoints..."
for endpoint in $(aws sagemaker list-endpoints --query 'Endpoints[*].EndpointName' --output text); do
    echo "  Deleting: $endpoint"
    aws sagemaker delete-endpoint --endpoint-name $endpoint 2>/dev/null || true
done

# Stop EC2 instances
echo "2. Stopping EC2 Instances..."
instances=$(aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=*omniverse*,*vlm*" "Name=instance-state-name,Values=running" \
    --query 'Reservations[*].Instances[*].InstanceId' \
    --output text)
if [ -n "$instances" ]; then
    echo "  Terminating: $instances"
    aws ec2 terminate-instances --instance-ids $instances
fi

# Stop training jobs
echo "3. Stopping Training Jobs..."
for job in $(aws sagemaker list-training-jobs --status-equals InProgress --query 'TrainingJobSummaries[*].TrainingJobName' --output text); do
    echo "  Stopping: $job"
    aws sagemaker stop-training-job --training-job-name $job 2>/dev/null || true
done

# Stop Studio apps
echo "4. Stopping Studio Apps..."
aws sagemaker list-apps --query 'Apps[?Status==`InService`]' --output json | \
jq -r '.[] | "\(.DomainId) \(.UserProfileName) \(.AppType) \(.AppName)"' | \
while read domain user type name; do
    echo "  Deleting: $name"
    aws sagemaker delete-app --domain-id $domain --user-profile-name $user --app-type $type --app-name $name 2>/dev/null || true
done

echo ""
echo "✅ Emergency cleanup complete!"
echo ""
echo "⏱️  Wait 2-3 minutes, then verify:"
echo "   aws sagemaker list-endpoints"
echo "   aws ec2 describe-instances --filters 'Name=instance-state-name,Values=running'"
```

**Usage:**
```bash
chmod +x emergency_cleanup.sh
./emergency_cleanup.sh
```

---

## 📞 Support

If resources won't stop:
1. Check IAM permissions
2. Verify correct AWS region
3. Check AWS Service Health Dashboard
4. Contact AWS Support if needed

---

## 🔗 Quick Links

- [SageMaker Console](https://console.aws.amazon.com/sagemaker/)
- [EC2 Console](https://console.aws.amazon.com/ec2/)
- [Billing Dashboard](https://console.aws.amazon.com/billing/)
- [Cost Explorer](https://console.aws.amazon.com/cost-management/home#/cost-explorer)
- [AWS Support](https://console.aws.amazon.com/support/)

---

**Remember:** It's better to stop resources and restart later than to leave them running and incur unexpected costs!
