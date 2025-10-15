"""
Module 2: Dataset Preparation - Auto-labeling Script

This is a simplified wrapper around the Nova Pro labeler.
For full functionality, see auto_label_with_nova.py
"""

import fiftyone as fo
from auto_label_with_nova import NovaProLabeler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def auto_label_image(sample, prompt, labeler):
    """
    Auto-label a single image using Amazon Nova Pro.

    Args:
        sample: FiftyOne sample
        prompt: VQA prompt
        labeler: NovaProLabeler instance

    Returns:
        Updated sample with auto-label
    """
    # Call Nova Pro API
    result = labeler.label_image(sample.filepath, prompt)

    if result:
        sample["auto-label"] = result["label"]
        sample["auto-label-confidence"] = result["confidence"]
        sample["auto-label-tokens"] = result["total_tokens"]

    return sample


def process_dataset(dataset_name, prompt, region_name="us-east-1"):
    """
    Process entire dataset with auto-labeling using Amazon Nova Pro.

    Args:
        dataset_name: Name of FiftyOne dataset
        prompt: VQA prompt for labeling
        region_name: AWS region for Bedrock
    """
    # Load dataset
    dataset = fo.load_dataset(dataset_name)

    logger.info("Processing %d samples with Amazon Nova Pro...", len(dataset))

    # Initialize Nova Pro labeler
    labeler = NovaProLabeler(region_name=region_name)

    # Process with progress bar
    successful = 0
    failed = 0

    for sample in dataset:
        sample = auto_label_image(sample, prompt, labeler)
        if "auto-label" in sample:
            successful += 1
        else:
            failed += 1
        sample.save()

    logger.info("✓ Completed auto-labeling")
    logger.info(f"  Successful: {successful}")
    logger.info(f"  Failed: {failed}")

    # Show label distribution
    logger.info("\nLabel Distribution:")
    label_counts = dataset.count_values("auto-label")
    for label, count in label_counts.items():
        logger.info(f"  {label}: {count}")

    # Show cost estimate
    cost_info = labeler.get_cost_estimate()
    logger.info("\nEstimated cost: $%.4f", cost_info["estimated_cost_usd"])

    return dataset


def quality_control(dataset, confidence_threshold=0.7):
    """
    Identify low-confidence predictions for manual review.

    Note: Nova Pro doesn't provide confidence scores, so this
    function is included for compatibility but may not be useful.

    Args:
        dataset: FiftyOne dataset
        confidence_threshold: Minimum confidence threshold

    Returns:
        View of low-confidence samples
    """
    try:
        low_conf = dataset.match(
            fo.ViewField("auto-label-confidence") < confidence_threshold
        )
        logger.info(
            "\nFound %d samples with confidence < %.2f",
            len(low_conf),
            confidence_threshold,
        )
        return low_conf.sort_by("auto-label-confidence")
    except (KeyError, AttributeError):
        logger.warning("Confidence scores not available for this dataset")
        return dataset.limit(0)


if __name__ == "__main__":
    import argparse

    parser_desc = "Auto-label dataset with Nova Pro"
    parser = argparse.ArgumentParser(description=parser_desc)
    parser.add_argument(
        "--dataset", type=str, required=True, help="FiftyOne dataset name"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Analyze this image and describe the safety level. Is it safe, "
            "caution, or danger?"
        ),
        help="Prompt for Nova Pro",
    )
    parser.add_argument(
        "--region",
        type=str,
        default="us-east-1",
        help="AWS region",
    )

    args = parser.parse_args()

    # Process dataset
    dataset = process_dataset(args.dataset, args.prompt, args.region)

    # Optional: Review low confidence samples
    review_view = quality_control(dataset)

    logger.info("\n✓ Auto-labeling complete!")
    launch_msg = (
        "Launch FiftyOne to review: "
        "fo.launch_app(dataset=fo.load_dataset('%s'))"
    )
    logger.info(launch_msg, args.dataset)
