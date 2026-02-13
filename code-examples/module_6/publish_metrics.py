"""
Module 6: Publish custom metrics to CloudWatch for VLM monitoring.

This script provides utilities to publish model accuracy and other custom
metrics that can be used by CloudWatch alarms.
"""

import argparse
import time
from datetime import datetime
from typing import Dict, Any
import boto3


def publish_model_accuracy(
    endpoint_name: str, accuracy: float, region: str = None
) -> Dict[str, Any]:
    """
    Publish model accuracy metric to CloudWatch.

    Args:
        endpoint_name: Name of the SageMaker endpoint
        accuracy: Accuracy value (0.0 to 1.0)
        region: AWS region (default: session default)

    Returns:
        dict: Response from CloudWatch
    """
    cloudwatch = boto3.client("cloudwatch", region_name=region)

    response = cloudwatch.put_metric_data(
        Namespace="VLM/CustomMetrics",
        MetricData=[
            {
                "MetricName": "ModelAccuracy",
                "Value": accuracy,
                "Unit": "None",
                "Timestamp": datetime.utcnow(),
                "Dimensions": [{"Name": "EndpointName", "Value": endpoint_name}],
            }
        ],
    )

    print(f"✅ Published accuracy: {accuracy:.2%} for endpoint: {endpoint_name}")
    return response


def publish_inference_metrics(
    endpoint_name: str,
    predictions: int,
    errors: int = 0,
    avg_latency_ms: float = None,
    region: str = None,
) -> Dict[str, Any]:
    """
    Publish inference metrics to CloudWatch.

    Args:
        endpoint_name: Name of the SageMaker endpoint
        predictions: Number of successful predictions
        errors: Number of errors
        avg_latency_ms: Average latency in milliseconds
        region: AWS region (default: session default)

    Returns:
        dict: Response from CloudWatch
    """
    cloudwatch = boto3.client("cloudwatch", region_name=region)

    metric_data = [
        {
            "MetricName": "SuccessfulPredictions",
            "Value": predictions,
            "Unit": "Count",
            "Timestamp": datetime.utcnow(),
            "Dimensions": [{"Name": "EndpointName", "Value": endpoint_name}],
        },
        {
            "MetricName": "PredictionErrors",
            "Value": errors,
            "Unit": "Count",
            "Timestamp": datetime.utcnow(),
            "Dimensions": [{"Name": "EndpointName", "Value": endpoint_name}],
        },
    ]

    if avg_latency_ms is not None:
        metric_data.append(
            {
                "MetricName": "CustomLatency",
                "Value": avg_latency_ms,
                "Unit": "Milliseconds",
                "Timestamp": datetime.utcnow(),
                "Dimensions": [{"Name": "EndpointName", "Value": endpoint_name}],
            }
        )

    response = cloudwatch.put_metric_data(
        Namespace="VLM/CustomMetrics", MetricData=metric_data
    )

    print(f"✅ Published inference metrics for endpoint: {endpoint_name}")
    print(f"   Predictions: {predictions}")
    print(f"   Errors: {errors}")
    if avg_latency_ms:
        print(f"   Avg Latency: {avg_latency_ms:.2f}ms")

    return response


def publish_data_quality_metrics(
    endpoint_name: str,
    data_drift_score: float = None,
    feature_drift_score: float = None,
    region: str = None,
) -> Dict[str, Any]:
    """
    Publish data quality metrics to CloudWatch.

    Args:
        endpoint_name: Name of the SageMaker endpoint
        data_drift_score: Overall data drift score (0.0 to 1.0)
        feature_drift_score: Feature drift score (0.0 to 1.0)
        region: AWS region (default: session default)

    Returns:
        dict: Response from CloudWatch
    """
    cloudwatch = boto3.client("cloudwatch", region_name=region)

    metric_data = []

    if data_drift_score is not None:
        metric_data.append(
            {
                "MetricName": "DataDriftScore",
                "Value": data_drift_score,
                "Unit": "None",
                "Timestamp": datetime.utcnow(),
                "Dimensions": [{"Name": "EndpointName", "Value": endpoint_name}],
            }
        )

    if feature_drift_score is not None:
        metric_data.append(
            {
                "MetricName": "FeatureDriftScore",
                "Value": feature_drift_score,
                "Unit": "None",
                "Timestamp": datetime.utcnow(),
                "Dimensions": [{"Name": "EndpointName", "Value": endpoint_name}],
            }
        )

    if not metric_data:
        print("⚠️  No metrics to publish")
        return {}

    response = cloudwatch.put_metric_data(
        Namespace="VLM/CustomMetrics", MetricData=metric_data
    )

    print(f"✅ Published data quality metrics for endpoint: {endpoint_name}")
    if data_drift_score is not None:
        print(f"   Data Drift Score: {data_drift_score:.3f}")
    if feature_drift_score is not None:
        print(f"   Feature Drift Score: {feature_drift_score:.3f}")

    return response


def simulate_metric_publishing(
    endpoint_name: str, duration_seconds: int = 60, interval_seconds: int = 10
):
    """
    Simulate publishing metrics over time (for testing alarms).

    Args:
        endpoint_name: Name of the SageMaker endpoint
        duration_seconds: How long to simulate (seconds)
        interval_seconds: Interval between publishes (seconds)
    """
    print(f"\n📊 Simulating metric publishing for {duration_seconds}s...")
    print(f"   Publishing every {interval_seconds}s")
    print("   Press Ctrl+C to stop\n")

    import random  # nosec B311 - used only for demo/simulation, not security

    start_time = time.time()

    try:
        while (time.time() - start_time) < duration_seconds:
            # Simulate varying accuracy for demo purposes
            # nosec B311 - random used only for simulation, not cryptographic purposes
            accuracy = 0.85 + random.uniform(-0.1, 0.1)
            accuracy = max(0.0, min(1.0, accuracy))

            # Publish metrics
            publish_model_accuracy(endpoint_name=endpoint_name, accuracy=accuracy)

            # nosec B311 - random used only for demo simulation
            publish_inference_metrics(
                endpoint_name=endpoint_name,
                predictions=random.randint(80, 120),
                errors=random.randint(0, 5),
                avg_latency_ms=random.uniform(50, 200),
            )

            # nosec B311 - random used only for demo simulation
            publish_data_quality_metrics(
                endpoint_name=endpoint_name,
                data_drift_score=random.uniform(0.0, 0.3),
            )

            print()
            time.sleep(
                interval_seconds
            )  # nosec - intentional delay for metric simulation

        print("✅ Simulation complete")

    except KeyboardInterrupt:
        print("\n⚠️  Simulation stopped by user")


def main():
    parser = argparse.ArgumentParser(
        description="Publish custom metrics to CloudWatch for VLM monitoring"
    )
    parser.add_argument(
        "--endpoint-name", required=True, help="Name of the SageMaker endpoint"
    )
    parser.add_argument(
        "--accuracy", type=float, help="Model accuracy (0.0 to 1.0)", default=None
    )
    parser.add_argument(
        "--predictions", type=int, help="Number of predictions", default=None
    )
    parser.add_argument("--errors", type=int, help="Number of errors", default=0)
    parser.add_argument(
        "--latency", type=float, help="Average latency in ms", default=None
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Simulate continuous metric publishing (for testing)",
    )
    parser.add_argument(
        "--duration", type=int, default=60, help="Simulation duration in seconds"
    )
    parser.add_argument(
        "--region", help="AWS region (default: session default)", default=None
    )

    args = parser.parse_args()

    print("=" * 70)
    print("PUBLISHING CLOUDWATCH METRICS")
    print("=" * 70)
    print(f"Endpoint: {args.endpoint_name}")
    print()

    try:
        if args.simulate:
            # Run simulation
            simulate_metric_publishing(
                endpoint_name=args.endpoint_name, duration_seconds=args.duration
            )
        else:
            # Publish single metrics
            if args.accuracy is not None:
                publish_model_accuracy(
                    endpoint_name=args.endpoint_name,
                    accuracy=args.accuracy,
                    region=args.region,
                )

            if args.predictions is not None:
                publish_inference_metrics(
                    endpoint_name=args.endpoint_name,
                    predictions=args.predictions,
                    errors=args.errors,
                    avg_latency_ms=args.latency,
                    region=args.region,
                )

            if args.accuracy is None and args.predictions is None:
                print("⚠️  No metrics specified. Use --accuracy or --predictions")
                print("   Or use --simulate to test alarm configurations")

        print("\n✅ Metrics published successfully")
        print("\nView metrics in CloudWatch:")
        print(
            f"https://console.aws.amazon.com/cloudwatch/home?region={args.region or 'us-east-1'}#metricsV2:"
        )

    except Exception as e:
        print(f"\n❌ Error publishing metrics: {e}")
        raise


if __name__ == "__main__":
    main()
