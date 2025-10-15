"""
Module 6: Set up CloudWatch alarms and SNS notifications for VLM monitoring.

This script creates SNS topics, subscribes email addresses, and configures
CloudWatch alarms for accuracy, data drift, and billing.
"""

import argparse
import boto3
from typing import List


def create_sns_topic_with_subscription(
    topic_name: str, email_addresses: List[str], region: str = None
) -> str:
    """
    Create SNS topic and subscribe email addresses.

    Args:
        topic_name: Name for the SNS topic
        email_addresses: List of email addresses to subscribe
        region: AWS region (default: session default)

    Returns:
        str: SNS topic ARN
    """
    sns = boto3.client("sns", region_name=region)

    # Create topic
    response = sns.create_topic(Name=topic_name)
    topic_arn = response["TopicArn"]
    print(f"✅ SNS Topic created: {topic_arn}")

    # Subscribe emails
    for email in email_addresses:
        sns.subscribe(TopicArn=topic_arn, Protocol="email", Endpoint=email)
        print(f"   📧 Subscription request sent to: {email}")

    print("\n⚠️  IMPORTANT: Check your email and confirm subscriptions!")
    return topic_arn


def create_accuracy_alarm(
    endpoint_name: str,
    sns_topic_arn: str,
    threshold: float = 0.85,
    region: str = None,
):
    """
    Create CloudWatch alarm for model accuracy drops.

    Note: This requires custom metrics to be published via publish_metrics.py

    Args:
        endpoint_name: Name of the SageMaker endpoint
        sns_topic_arn: SNS topic ARN for notifications
        threshold: Accuracy threshold (alert if below this value)
        region: AWS region (default: session default)
    """
    cloudwatch = boto3.client("cloudwatch", region_name=region)

    alarm_name = f"VLM-Accuracy-{endpoint_name}"

    cloudwatch.put_metric_alarm(
        AlarmName=alarm_name,
        AlarmDescription=f"Alert when model accuracy drops below {threshold:.0%}",
        MetricName="ModelAccuracy",
        Namespace="VLM/CustomMetrics",
        Statistic="Average",
        Period=300,  # 5 minutes
        EvaluationPeriods=2,  # 2 consecutive periods
        Threshold=threshold,
        ComparisonOperator="LessThanThreshold",
        AlarmActions=[sns_topic_arn],
        Dimensions=[{"Name": "EndpointName", "Value": endpoint_name}],
    )

    print(f"✅ Accuracy alarm created: {alarm_name}")
    print(f"   Threshold: {threshold:.0%}")
    print(
        f"   ⚠️  Note: Requires publishing ModelAccuracy metric via publish_metrics.py"
    )


def create_latency_alarm(
    endpoint_name: str, sns_topic_arn: str, threshold_ms: int = 1000, region: str = None
):
    """
    Create CloudWatch alarm for high model latency.

    Args:
        endpoint_name: Name of the SageMaker endpoint
        sns_topic_arn: SNS topic ARN for notifications
        threshold_ms: Latency threshold in milliseconds
        region: AWS region (default: session default)
    """
    cloudwatch = boto3.client("cloudwatch", region_name=region)

    alarm_name = f"VLM-Latency-{endpoint_name}"

    cloudwatch.put_metric_alarm(
        AlarmName=alarm_name,
        AlarmDescription=f"Alert when model latency exceeds {threshold_ms}ms",
        MetricName="ModelLatency",
        Namespace="AWS/SageMaker",
        Statistic="Average",
        Period=300,
        EvaluationPeriods=2,
        Threshold=threshold_ms,
        ComparisonOperator="GreaterThanThreshold",
        AlarmActions=[sns_topic_arn],
        Dimensions=[
            {"Name": "EndpointName", "Value": endpoint_name},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ],
    )

    print(f"✅ Latency alarm created: {alarm_name}")
    print(f"   Threshold: {threshold_ms}ms")


def create_invocation_alarm(
    endpoint_name: str,
    sns_topic_arn: str,
    threshold: int = 1000,
    region: str = None,
):
    """
    Create CloudWatch alarm for high invocation rate.

    Args:
        endpoint_name: Name of the SageMaker endpoint
        sns_topic_arn: SNS topic ARN for notifications
        threshold: Invocation threshold per 5 minutes
        region: AWS region (default: session default)
    """
    cloudwatch = boto3.client("cloudwatch", region_name=region)

    alarm_name = f"VLM-HighTraffic-{endpoint_name}"

    cloudwatch.put_metric_alarm(
        AlarmName=alarm_name,
        AlarmDescription=f"Alert when invocations exceed {threshold} per 5 minutes",
        MetricName="Invocations",
        Namespace="AWS/SageMaker",
        Statistic="Sum",
        Period=300,
        EvaluationPeriods=1,
        Threshold=threshold,
        ComparisonOperator="GreaterThanThreshold",
        AlarmActions=[sns_topic_arn],
        Dimensions=[
            {"Name": "EndpointName", "Value": endpoint_name},
            {"Name": "VariantName", "Value": "AllTraffic"},
        ],
    )

    print(f"✅ High traffic alarm created: {alarm_name}")
    print(f"   Threshold: {threshold} invocations per 5 minutes")


def create_billing_alarm(
    sns_topic_arn: str, threshold_usd: float = 50.0, region: str = "us-east-1"
):
    """
    Create CloudWatch alarm for AWS billing.

    Note: Billing metrics are only available in us-east-1 region.

    Args:
        sns_topic_arn: SNS topic ARN for notifications
        threshold_usd: Dollar threshold (alert if estimated charges exceed this)
        region: Must be us-east-1 for billing metrics
    """
    cloudwatch = boto3.client("cloudwatch", region_name=region)

    alarm_name = "VLM-BillingAlert"

    cloudwatch.put_metric_alarm(
        AlarmName=alarm_name,
        AlarmDescription=f"Alert when AWS charges exceed ${threshold_usd}",
        MetricName="EstimatedCharges",
        Namespace="AWS/Billing",
        Statistic="Maximum",
        Period=21600,  # 6 hours
        EvaluationPeriods=1,
        Threshold=threshold_usd,
        ComparisonOperator="GreaterThanThreshold",
        AlarmActions=[sns_topic_arn],
        Dimensions=[{"Name": "Currency", "Value": "USD"}],
    )

    print(f"✅ Billing alarm created: {alarm_name}")
    print(f"   Threshold: ${threshold_usd}")
    print(f"   ⚠️  Note: Billing alarms must be created in us-east-1 region")


def main():
    parser = argparse.ArgumentParser(
        description="Set up CloudWatch alarms for VLM monitoring"
    )
    parser.add_argument(
        "--endpoint-name", required=True, help="Name of the SageMaker endpoint"
    )
    parser.add_argument(
        "--email",
        required=True,
        action="append",
        help="Email address for alerts (can specify multiple times)",
    )
    parser.add_argument(
        "--region", help="AWS region (default: session default)", default=None
    )
    parser.add_argument(
        "--accuracy-threshold",
        type=float,
        default=0.85,
        help="Accuracy threshold (default: 0.85)",
    )
    parser.add_argument(
        "--latency-threshold",
        type=int,
        default=1000,
        help="Latency threshold in ms (default: 1000)",
    )
    parser.add_argument(
        "--billing-threshold",
        type=float,
        default=50.0,
        help="Billing threshold in USD (default: 50.0)",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("SETTING UP CLOUDWATCH ALARMS")
    print("=" * 70)
    print(f"Endpoint: {args.endpoint_name}")
    print(f"Email(s): {', '.join(args.email)}")
    print()

    try:
        # Create SNS topic and subscriptions
        print("📧 Creating SNS topic...")
        topic_arn = create_sns_topic_with_subscription(
            topic_name="VLMModelAlerts", email_addresses=args.email, region=args.region
        )
        print()

        # Create alarms
        print("⏰ Creating CloudWatch alarms...")
        create_accuracy_alarm(
            endpoint_name=args.endpoint_name,
            sns_topic_arn=topic_arn,
            threshold=args.accuracy_threshold,
            region=args.region,
        )

        create_latency_alarm(
            endpoint_name=args.endpoint_name,
            sns_topic_arn=topic_arn,
            threshold_ms=args.latency_threshold,
            region=args.region,
        )

        create_invocation_alarm(
            endpoint_name=args.endpoint_name,
            sns_topic_arn=topic_arn,
            threshold=1000,
            region=args.region,
        )

        print()
        print("💰 Creating billing alarm (in us-east-1)...")
        create_billing_alarm(
            sns_topic_arn=topic_arn,
            threshold_usd=args.billing_threshold,
            region="us-east-1",
        )

        print("\n" + "=" * 70)
        print("✅ ALARMS CONFIGURED SUCCESSFULLY")
        print("=" * 70)
        print("\nNext steps:")
        print("1. Check your email and confirm SNS subscriptions")
        print(
            "2. Publish custom metrics: python code-examples/module_6/publish_metrics.py"
        )
        print("3. Monitor alarms in CloudWatch console")
        print(
            f"   https://console.aws.amazon.com/cloudwatch/home?region={args.region or 'us-east-1'}#alarmsV2:"
        )

    except Exception as e:
        print(f"\n❌ Error setting up alarms: {e}")
        raise


if __name__ == "__main__":
    main()
