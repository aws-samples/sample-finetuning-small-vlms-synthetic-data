"""
Module 1: Environment Setup - Validation Script
"""

import boto3
import sagemaker
import fiftyone as fo

def validate_environment():
    """Validate that all required packages are installed and configured."""
    
    print("=" * 60)
    print("Environment Validation")
    print("=" * 60)
    
    # Check SageMaker
    print(f"\n✓ SageMaker Version: {sagemaker.__version__}")
    
    # Check FiftyOne
    print(f"✓ FiftyOne Version: {fo.__version__}")
    
    # Check AWS credentials
    try:
        sts = boto3.client('sts')
        identity = sts.get_caller_identity()
        print(f"✓ AWS Account ID: {identity['Account']}")
        print(f"✓ AWS User ARN: {identity['Arn']}")
    except Exception as e:
        print(f"✗ AWS credentials error: {e}")
        return False
    
    # Check SageMaker session
    try:
        sess = sagemaker.Session()
        region = sess.boto_region_name
        print(f"✓ SageMaker Region: {region}")
        print(f"✓ Default S3 Bucket: {sess.default_bucket()}")
    except Exception as e:
        print(f"✗ SageMaker session error: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("✓ All checks passed! Environment is ready.")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    validate_environment()
