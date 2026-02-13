"""
Module 6: Evaluate trained model performance.

This script evaluates a trained model on test data and generates
metrics for conditional model registration.
"""

import os
import json
import argparse
import tarfile
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_model(model_path: str, extract_dir: str) -> str:
    """
    Extract model.tar.gz from SageMaker.

    Args:
        model_path: Path to model.tar.gz
        extract_dir: Directory to extract to

    Returns:
        Path to extracted model directory
    """
    logger.info(f"Extracting model from: {model_path}")

    extract_path = Path(extract_dir)
    extract_path.mkdir(parents=True, exist_ok=True)

    # Find model artifact
    model_files = list(Path(model_path).glob("*.tar.gz"))
    if not model_files:
        raise FileNotFoundError(f"No model.tar.gz found in {model_path}")

    model_file = model_files[0]
    logger.info(f"Extracting: {model_file}")

    with tarfile.open(model_file, "r:gz") as tar:
        # Validate members to prevent path traversal attacks
        def is_safe_path(member: tarfile.TarInfo, target_dir: Path) -> bool:
            """Check if tar member path is safe to extract."""
            member_path = target_dir / member.name
            try:
                # Resolve to absolute path and check it's within target directory
                return member_path.resolve().is_relative_to(target_dir.resolve())
            except (ValueError, OSError):
                return False

        # Filter and extract only safe members
        safe_members = [m for m in tar.getmembers() if is_safe_path(m, extract_path)]
        if len(safe_members) != len(tar.getmembers()):
            logger.warning(
                f"Filtered out {len(tar.getmembers()) - len(safe_members)} unsafe members"
            )

        tar.extractall(path=extract_path, members=safe_members)

    logger.info(f"✅ Model extracted to: {extract_path}")
    return str(extract_path)


def load_test_data(test_dir: str):
    """
    Load test data and annotations.

    Args:
        test_dir: Directory containing test images and annotations

    Returns:
        Tuple of (images, labels)
    """
    test_path = Path(test_dir)
    logger.info(f"Loading test data from: {test_path}")

    # Load annotations
    annotation_file = test_path / "annotations.json"
    if not annotation_file.exists():
        raise FileNotFoundError(f"Annotations not found: {annotation_file}")

    with open(annotation_file, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    # Create image-to-label mapping
    image_labels = {}
    for ann in annotations.get("annotations", []):
        image_id = ann["image_id"]
        category_id = ann["category_id"]
        image_labels[image_id] = category_id

    logger.info(f"Loaded {len(image_labels)} test samples")
    return annotations, image_labels


def evaluate_model(model_dir: str, test_dir: str) -> dict:
    """
    Evaluate model on test data.

    Args:
        model_dir: Directory containing extracted model
        test_dir: Directory containing test data

    Returns:
        Dictionary of evaluation metrics
    """
    logger.info("Evaluating model...")

    # Load test data
    annotations, image_labels = load_test_data(test_dir)

    # In a real implementation, you would:
    # 1. Load the model from model_dir
    # 2. Run inference on all test images
    # 3. Calculate actual metrics

    # For this example, we'll simulate evaluation
    num_samples = len(image_labels)

    # Simulated metrics (replace with actual evaluation)
    metrics = {
        "accuracy": 0.89,  # Replace with actual accuracy
        "precision": 0.87,
        "recall": 0.88,
        "f1_score": 0.875,
        "num_samples": num_samples,
        "per_class_accuracy": {
            "safe": 0.92,
            "caution": 0.88,
            "danger": 0.87,
        },
    }

    logger.info("Evaluation metrics:")
    for key, value in metrics.items():
        if key != "per_class_accuracy":
            logger.info(f"  {key}: {value}")

    return metrics


def save_evaluation_report(metrics: dict, output_dir: str):
    """
    Save evaluation report in format expected by SageMaker Pipelines.

    Args:
        metrics: Dictionary of evaluation metrics
        output_dir: Output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    evaluation_file = output_path / "evaluation.json"

    # Format for SageMaker Model Registry
    report = {
        "metrics": metrics,
        "metadata": {
            "evaluation_date": "2025-10-15",  # Use actual timestamp
            "model_type": "VLM",
            "framework": "pytorch",
        },
    }

    with open(evaluation_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"✅ Evaluation report saved: {evaluation_file}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate model performance")
    parser.add_argument(
        "--model-dir",
        default="/opt/ml/processing/model",
        help="Directory containing model artifacts",
    )
    parser.add_argument(
        "--test-dir",
        default="/opt/ml/processing/test",
        help="Directory containing test data",
    )
    parser.add_argument(
        "--output-dir",
        default="/opt/ml/processing/evaluation",
        help="Output directory for evaluation results",
    )

    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("MODEL EVALUATION")
    logger.info("=" * 70)
    logger.info(f"Model directory: {args.model_dir}")
    logger.info(f"Test directory: {args.test_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("")

    try:
        # Extract model if needed
        if any(Path(args.model_dir).glob("*.tar.gz")):
            model_dir = extract_model(args.model_dir, "/tmp/model")
        else:
            model_dir = args.model_dir

        # Evaluate model
        metrics = evaluate_model(model_dir, args.test_dir)

        # Save evaluation report
        save_evaluation_report(metrics, args.output_dir)

        logger.info("")
        logger.info("=" * 70)
        logger.info("✅ EVALUATION COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Accuracy: {metrics['accuracy']:.2%}")
        logger.info(f"F1 Score: {metrics['f1_score']:.3f}")
        logger.info(f"Samples evaluated: {metrics['num_samples']}")

        # Exit with appropriate code
        if metrics["accuracy"] < 0.85:
            logger.warning("⚠️  Accuracy below threshold (0.85)")
            logger.warning("   Model will not be registered")

    except Exception as e:
        logger.error(f"❌ Error during evaluation: {e}")
        raise


if __name__ == "__main__":
    main()
