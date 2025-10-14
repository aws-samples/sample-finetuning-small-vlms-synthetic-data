# Configuration Files

This directory contains AWS configuration files for the VLM workshop.

## Files

### `iam-sagemaker-execution-policy.json`
**Purpose:** Least-privilege IAM policy for SageMaker execution role

**Usage:**
```bash
# Create the policy
aws iam create-policy \
    --policy-name VLM-Workshop-SageMaker-Policy \
    --policy-document file://config/iam-sagemaker-execution-policy.json

# Attach to your SageMaker execution role
aws iam attach-role-policy \
    --role-name SageMaker-VLM-Workshop-Role \
    --policy-arn arn:aws:iam::YOUR_ACCOUNT_ID:policy/VLM-Workshop-SageMaker-Policy
```

**What it allows:**
- SageMaker training jobs, models, and endpoints (with `vlm-*` prefix only)
- S3 access to SageMaker default buckets
- ECR access for container images
- CloudWatch Logs for monitoring
- Bedrock access for Amazon Nova models

**Security features:**
- Resources limited to `vlm-*` naming convention
- S3 access restricted to SageMaker buckets
- Bedrock limited to Nova models only
- No wildcard permissions on sensitive resources

### `s3-lifecycle-policy.json`
**Purpose:** S3 lifecycle rules to manage storage costs

**Usage:**
```bash
# Apply to your S3 bucket
aws s3api put-bucket-lifecycle-configuration \
    --bucket vlm-workshop-${AWS_ACCOUNT_ID} \
    --lifecycle-configuration file://config/s3-lifecycle-policy.json
```

**What it does:**
- Deletes training data after 30 days
- Transitions model artifacts to Infrequent Access storage after 7 days
- Helps reduce storage costs automatically

**Cost savings:**
- Standard storage: $0.023/GB/month
- IA storage: $0.0125/GB/month (45% savings)
- Automatic cleanup prevents forgotten resources

## Best Practices

### For Development/Testing
Use AWS managed policies for simplicity:
- `AmazonSageMakerFullAccess`
- `AmazonBedrockFullAccess`

### For Production
Use the custom policy (`iam-sagemaker-execution-policy.json`) with these additional restrictions:
1. Replace `*` in ARNs with specific account IDs
2. Limit regions to only those you use
3. Add resource tags for cost tracking
4. Enable CloudTrail for audit logging

### Cost Management
1. Apply the S3 lifecycle policy immediately
2. Set up billing alarms
3. Use spot instances for training
4. Delete endpoints when not in use
5. Review costs weekly

## Customization

### To restrict to specific regions:
Replace `*` in ARNs with your region, e.g.:
```json
"Resource": "arn:aws:sagemaker:us-east-1:*:training-job/vlm-*"
```

### To restrict to your account:
Replace the second `*` with your account ID:
```json
"Resource": "arn:aws:sagemaker:*:123456789012:training-job/vlm-*"
```

### To add more S3 buckets:
Add to the S3Access statement:
```json
"Resource": [
    "arn:aws:s3:::sagemaker-*/*",
    "arn:aws:s3:::sagemaker-*",
    "arn:aws:s3:::my-custom-bucket/*",
    "arn:aws:s3:::my-custom-bucket"
]
```

## Troubleshooting

### "Access Denied" errors
1. Check the IAM policy is attached to your role
2. Verify resource names match the `vlm-*` pattern
3. Ensure you're using the correct region
4. Check CloudTrail logs for detailed error messages

### Lifecycle policy not working
1. Verify the policy is applied: `aws s3api get-bucket-lifecycle-configuration --bucket BUCKET_NAME`
2. Check object prefixes match the rules
3. Wait 24 hours for first execution
4. Enable S3 logging to debug

## Security Checklist

- [ ] IAM policy uses least-privilege principles
- [ ] Resources restricted by naming convention
- [ ] S3 buckets have versioning enabled
- [ ] CloudTrail logging enabled
- [ ] Billing alarms configured
- [ ] MFA enabled on AWS account
- [ ] Access keys rotated regularly
- [ ] No hardcoded credentials in code

## References

- [AWS SageMaker IAM Roles](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html)
- [S3 Lifecycle Configuration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lifecycle-mgmt.html)
- [AWS Security Best Practices](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html)
