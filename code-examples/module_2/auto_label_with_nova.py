"""
Module 2: Dataset Preparation - Auto-labeling with Amazon Nova Pro

This script uses Amazon Nova Pro via AWS Bedrock to automatically label images
for VLM training. Nova Pro is a multimodal model that can analyze images and
generate descriptive labels.

Prerequisites:
- AWS credentials configured
- Access to Amazon Bedrock with Nova Pro model
- FiftyOne installed
"""

import json
import base64
import logging
from typing import Dict, Optional
from pathlib import Path
import time

import boto3
from botocore.exceptions import ClientError
import fiftyone as fo
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class NovaProLabeler:
    """
    Auto-labeling service using Amazon Nova Pro via Bedrock.
    """

    def __init__(
        self,
        region_name: str = "us-east-1",
        model_id: str = "amazon.nova-pro-v1:0",
        max_retries: int = 3,
        retry_delay: int = 2,
    ):
        """
        Initialize Nova Pro labeler.

        Args:
            region_name: AWS region for Bedrock
            model_id: Nova Pro model ID
            max_retries: Maximum number of retry attempts
            retry_delay: Delay between retries in seconds
        """
        self.model_id = model_id
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Initialize Bedrock client
        try:
            self.bedrock_runtime = boto3.client(
                service_name="bedrock-runtime", region_name=region_name
            )
            logger.info(f"✓ Connected to Bedrock in {region_name}")
            logger.info(f"✓ Using model: {model_id}")
        except Exception as e:
            logger.error(f"Failed to initialize Bedrock client: {e}")
            raise

        # Cost tracking
        self.total_requests = 0
        self.total_tokens = 0
        self.failed_requests = 0

    def encode_image(self, image_path: str) -> str:
        """
        Encode image to base64 string.

        Args:
            image_path: Path to image file

        Returns:
            Base64 encoded image string
        """
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def label_image(
        self,
        image_path: str,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 500,
    ) -> Optional[Dict]:
        """
        Label a single image using Nova Pro.

        Args:
            image_path: Path to image file
            prompt: Prompt for the model
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens in response

        Returns:
            Dictionary with label and metadata, or None if failed
        """
        for attempt in range(self.max_retries):
            try:
                # Encode image
                image_base64 = self.encode_image(image_path)

                # Detect image format from file extension
                image_format = Path(image_path).suffix.lower().lstrip(".")
                # Map common formats to Bedrock-supported formats
                format_mapping = {
                    "jpg": "jpeg",
                    "jpeg": "jpeg",
                    "png": "png",
                    "gif": "gif",
                    "webp": "webp",
                }
                bedrock_format = format_mapping.get(
                    image_format, "jpeg"
                )  # Default to jpeg

                # Prepare request
                request_body = {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "image": {
                                        "format": bedrock_format,
                                        "source": {"bytes": image_base64},
                                    }
                                },
                                {"text": prompt},
                            ],
                        }
                    ],
                    "inferenceConfig": {
                        "temperature": temperature,
                        "max_new_tokens": max_tokens,
                    },
                }

                # Call Bedrock
                response = self.bedrock_runtime.invoke_model(
                    modelId=self.model_id, body=json.dumps(request_body)
                )

                # Parse response
                response_body = json.loads(response["body"].read())

                # Extract text from response
                output_section = response_body.get("output", {})
                message = output_section.get("message")
                if message:
                    contents = message.get("content", [])
                    if contents:
                        first_content = contents[0]
                        label_text = first_content.get("text", "")

                        # Track usage
                        self.total_requests += 1
                        usage = response_body.get("usage", {})
                        input_tokens = usage.get("inputTokens", 0)
                        output_tokens = usage.get("outputTokens", 0)
                        total_tokens = input_tokens + output_tokens
                        self.total_tokens += total_tokens

                        # Nova Pro doesn't provide confidence scores.
                        # Default to 1.0 for downstream steps.
                        return {
                            "label": label_text.strip(),
                            "confidence": 1.0,
                            "model": self.model_id,
                            "input_tokens": input_tokens,
                            "output_tokens": output_tokens,
                            "total_tokens": total_tokens,
                        }

                logger.warning("Unexpected response format for %s", image_path)
                return None

            except ClientError as e:
                error_code = e.response["Error"]["Code"]
                error_message = e.response["Error"]["Message"]

                if error_code == "ThrottlingException":
                    logger.warning(
                        "Rate limited, retrying in %ss...",
                        self.retry_delay,
                    )
                    time.sleep(self.retry_delay)
                    continue
                elif error_code == "ModelNotReadyException":
                    logger.error(
                        "Model not ready. Ensure you have access to %s",
                        self.model_id,
                    )
                    return None
                else:
                    logger.error(
                        "Bedrock error: %s - %s",
                        error_code,
                        error_message,
                    )
                    return None

            except Exception as e:
                logger.error("Error labeling %s: %s", image_path, e)
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                    continue
                return None

        self.failed_requests += 1
        return None

    def get_cost_estimate(self) -> Dict[str, float]:
        """
        Estimate costs based on usage.

        Nova Pro pricing (as of 2024):
        - Input: $0.0008 per 1K tokens
        - Output: $0.0032 per 1K tokens

        Returns:
            Dictionary with cost breakdown
        """
        # These are example prices - check AWS pricing for current rates
        input_cost_per_1k = 0.0008
        output_cost_per_1k = 0.0032

        # Rough estimate: ~1000 tokens per image (input) + 100 tokens (output)
        estimated_input_tokens = self.total_requests * 1000
        estimated_output_tokens = self.total_requests * 100

        input_cost = (estimated_input_tokens / 1000) * input_cost_per_1k
        output_cost = (estimated_output_tokens / 1000) * output_cost_per_1k
        total_cost = input_cost + output_cost

        return {
            "total_requests": self.total_requests,
            "failed_requests": self.failed_requests,
            "estimated_input_tokens": estimated_input_tokens,
            "estimated_output_tokens": estimated_output_tokens,
            "estimated_cost_usd": round(total_cost, 4),
            "input_cost_usd": round(input_cost, 4),
            "output_cost_usd": round(output_cost, 4),
        }


def auto_label_dataset(
    dataset_name: str,
    prompt: str,
    region_name: str = "us-east-1",
    model_id: str = "amazon.nova-pro-v1:0",
    max_samples: Optional[int] = None,
    skip_existing: bool = True,
) -> fo.Dataset:
    """
    Auto-label an entire FiftyOne dataset using Nova Pro.

    Args:
        dataset_name: Name of FiftyOne dataset
        prompt: Prompt template for labeling
        region_name: AWS region
        model_id: Nova Pro model ID
        max_samples: Maximum samples to label (None for all)
        skip_existing: Skip samples that already have labels

    Returns:
        Updated FiftyOne dataset
    """
    # Load dataset
    logger.info("Loading dataset: %s", dataset_name)
    dataset = fo.load_dataset(dataset_name)

    # Filter samples
    samples_to_label = dataset
    if skip_existing:
        samples_to_label = dataset.match(~fo.ViewField("nova_label").exists())

    if max_samples:
        samples_to_label = samples_to_label.limit(max_samples)

    total_samples = len(samples_to_label)
    logger.info("Labeling %d samples...", total_samples)

    # Initialize labeler
    labeler = NovaProLabeler(region_name=region_name, model_id=model_id)

    # Process samples
    successful = 0
    failed = 0

    with tqdm(total=total_samples, desc="Labeling images") as pbar:
        for sample in samples_to_label:
            # Get image path
            image_path = sample.filepath

            # Label image
            result = labeler.label_image(image_path, prompt)

            if result:
                # Add label to sample
                sample["nova_label"] = result["label"]
                sample["nova_confidence"] = result["confidence"]
                sample["nova_model"] = result["model"]
                sample["nova_tokens"] = result["total_tokens"]
                sample.save()
                successful += 1
            else:
                failed += 1

            pbar.update(1)
            pbar.set_postfix({"success": successful, "failed": failed})

    # Print summary
    logger.info("\n%s", "=" * 60)
    logger.info("Auto-labeling Summary")
    logger.info("%s", "=" * 60)
    logger.info("Total samples: %d", total_samples)
    logger.info("Successfully labeled: %d", successful)
    logger.info("Failed: %d", failed)
    if total_samples:
        success_rate = (successful / total_samples) * 100
        logger.info("Success rate: %.1f%%", success_rate)

    # Print cost estimate
    cost_info = labeler.get_cost_estimate()
    logger.info("\nCost Estimate:")
    logger.info("  Total requests: %d", cost_info["total_requests"])
    estimated_input_tokens = cost_info["estimated_input_tokens"]
    estimated_output_tokens = cost_info["estimated_output_tokens"]
    total_tokens = estimated_input_tokens + estimated_output_tokens
    logger.info("  Estimated tokens: %s", format(total_tokens, ","))
    logger.info("  Estimated cost: $%.4f", cost_info["estimated_cost_usd"])
    logger.info("  (Actual costs may vary based on image complexity)")

    # Show label distribution
    if successful > 0:
        logger.info("\nLabel Distribution:")
        label_counts = dataset.count_values("nova_label")
        sorted_counts = sorted(
            label_counts.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        for label, count in sorted_counts[:10]:
            logger.info("  %s: %d", label, count)

    return dataset


def create_training_labels(
    dataset: fo.Dataset,
    label_mapping: Dict[str, int],
    source_field: str = "nova_label",
    target_field: str = "ground_truth",
) -> fo.Dataset:
    """
    Convert Nova Pro text labels to categorical labels for training.

    Args:
        dataset: FiftyOne dataset
        label_mapping: Dictionary mapping text labels to category IDs
        source_field: Field containing Nova Pro labels
        target_field: Field to store categorical labels

    Returns:
        Updated dataset
    """
    logger.info(
        "Converting labels from '%s' to '%s'",
        source_field,
        target_field,
    )

    converted = 0
    for sample in dataset:
        if source_field in sample:
            text_label = sample[source_field].lower()

            # Find matching category
            category_id = None
            for category_text, cat_id in label_mapping.items():
                if category_text.lower() in text_label:
                    category_id = category_text
                    break

            if category_id is not None:
                sample[target_field] = fo.Classification(label=str(category_id))
                sample.save()
                converted += 1

    logger.info("✓ Converted %d labels", converted)
    return dataset


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Auto-label images using Amazon Nova Pro"
    )
    parser.add_argument(
        "--dataset", type=str, required=True, help="FiftyOne dataset name"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Analyze this image and describe the safety level. Is it safe, "
            "caution, or danger? Provide a brief explanation."
        ),
        help="Prompt for Nova Pro",
    )
    parser.add_argument(
        "--region",
        type=str,
        default="us-east-1",
        help="AWS region",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples to label",
    )

    args = parser.parse_args()

    # Run auto-labeling
    dataset = auto_label_dataset(
        dataset_name=args.dataset,
        prompt=args.prompt,
        region_name=args.region,
        max_samples=args.max_samples,
    )

    # Example: Convert to categorical labels
    label_mapping = {"safe": 0, "caution": 1, "danger": 2}

    dataset = create_training_labels(dataset, label_mapping)

    logger.info("\n✓ Auto-labeling complete!")
    logger.info("Launch FiftyOne to review:")
    logger.info(
        "  fo.launch_app(dataset=fo.load_dataset('%s'))",
        args.dataset,
    )
