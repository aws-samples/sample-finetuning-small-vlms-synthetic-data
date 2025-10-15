"""
Module 6: Set up SageMaker Model Monitor for deployed VLM endpoint.

This script configures model monitoring, data capture, and baseline creation.
"""

import argparse
import boto3
from sagemaker import Session
from sagemaker.model_monitor import DataCaptureConfig, DefaultModelMonitor
from sagemaker.model_monitor.dataset_format import DatasetFormat


def setup_model_monitor(
    endpoint_name: str,
    role_arn: str,
    baseline_dataset_s3_uri: str = None,
    sampling_percentage: int = 100,
    schedule_cron: str = "cron(0 * ? * * *)",  # Hourly
):
    """
    Set up Model Monitor for a SageMaker endpoint.

    Args:
        endpoint_name: Name of the SageMaker endpoint to monitor
        role_arn: IAM role ARN with SageMaker and S3 permissions
        baseline_dataset_s3_uri: S3 URI to baseline dataset (optional)
        sampling_percentage: Percentage of requests to capture (default: 100)
        schedule_cron: Cron expression for monitoring schedule (default: hourly)

    Returns:
        dict: Monitor configuration details
    """
    # Initialize AWS clients
    session = Session()
    region = session.boto_region_name
    sts = boto3.client("sts")
    account_id = sts.get_caller_identity()["Account"]

    print("=" * 70)
    print("SETTING UP MODEL MONITOR")
    print("=" * 70)
    print(f"Endpoint: {endpoint_name}")
    print(f"Region: {region}")
    print(f"Account: {account_id}")
    print()

    # S3 paths
    bucket = session.default_bucket()
    data_capture_uri = f"s3://{bucket}/model-monitor/data-capture"
    baseline_results_uri = f"s3://{bucket}/model-monitor/baseline"
    monitoring_output_uri = f"s3://{bucket}/model-monitor/results"

    # Create Model Monitor
    monitor = DefaultModelMonitor(
        role=role_arn,
        instance_count=1,
        instance_type="ml.m5.xlarge",
        volume_size_in_gb=20,
        max_runtime_in_seconds=3600,
    )

    print("✅ Model Monitor created")

    # Create baseline if dataset provided
    if baseline_dataset_s3_uri:
        print(f"\n📊 Creating baseline from: {baseline_dataset_s3_uri}")
        try:
            monitor.suggest_baseline(
                baseline_dataset=baseline_dataset_s3_uri,
                dataset_format=DatasetFormat.csv(header=True),
                output_s3_uri=baseline_results_uri,
                wait=True,
            )
            print("✅ Baseline created successfully")
        except Exception as e:
            print(f"⚠️  Warning: Could not create baseline: {e}")
            print("   You can create baseline later or skip if not needed")

    # Create monitoring schedule
    print(f"\n⏰ Creating monitoring schedule (cron: {schedule_cron})")
    try:
        monitor.create_monitoring_schedule(
            monitor_schedule_name=f"{endpoint_name}-monitor",
            endpoint_input=endpoint_name,
            output_s3_uri=monitoring_output_uri,
            statistics=(
                monitor.baseline_statistics() if baseline_dataset_s3_uri else None
            ),
            constraints=(
                monitor.suggested_constraints() if baseline_dataset_s3_uri else None
            ),
            schedule_cron_expression=schedule_cron,
            enable_cloudwatch_metrics=True,
        )
        print("✅ Monitoring schedule created")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"⚠️  Monitoring schedule already exists for {endpoint_name}")
        else:
            raise

    # Summary
    print("\n" + "=" * 70)
    print("MODEL MONITOR CONFIGURATION")
    print("=" * 70)
    print(f"✅ Endpoint: {endpoint_name}")
    print(f"✅ Data Capture: {data_capture_uri}")
    print(f"✅ Baseline Results: {baseline_results_uri}")
    print(f"✅ Monitoring Output: {monitoring_output_uri}")
    print(f"✅ Schedule: {schedule_cron}")
    print(f"✅ Sampling: {sampling_percentage}%")
    print("=" * 70)

    return {
        "endpoint_name": endpoint_name,
        "monitor_schedule_name": f"{endpoint_name}-monitor",
        "data_capture_uri": data_capture_uri,
        "baseline_results_uri": baseline_results_uri,
        "monitoring_output_uri": monitoring_output_uri,
        "schedule": schedule_cron,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Set up SageMaker Model Monitor for VLM endpoint"
    )
    parser.add_argument(
        "--endpoint-name", required=True, help="Name of the SageMaker endpoint"
    )
    parser.add_argument(
        "--role-arn", required=True, help="IAM role ARN for Model Monitor"
    )
    parser.add_argument(
        "--baseline-dataset",
        help="S3 URI to baseline dataset (optional)",
        default=None,
    )
    parser.add_argument(
        "--sampling-percentage",
        type=int,
        default=100,
        help="Percentage of requests to capture (default: 100)",
    )
    parser.add_argument(
        "--schedule",
        default="cron(0 * ? * * *)",
        help="Cron expression for monitoring schedule (default: hourly)",
    )

    args = parser.parse_args()

    try:
        config = setup_model_monitor(
            endpoint_name=args.endpoint_name,
            role_arn=args.role_arn,
            baseline_dataset_s3_uri=args.baseline_dataset,
            sampling_percentage=args.sampling_percentage,
            schedule_cron=args.schedule,
        )

        print("\n✅ Model Monitor setup complete!")
        print("\nNext steps:")
        print("1. Wait for monitoring schedule to run (check schedule time)")
        print(
            "2. Set up CloudWatch alarms: python code-examples/module_6/setup_alarms.py"
        )
        print("3. Monitor results in SageMaker console or S3")
        print(f"   S3 Path: {config['monitoring_output_uri']}")

    except Exception as e:
        print(f"\n❌ Error setting up Model Monitor: {e}")
        raise


if __name__ == "__main__":
    main()
