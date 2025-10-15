"""
Module 4: Model Training - Complete Training Script with Data Loader

This script works both locally and on SageMaker Training Jobs.
It includes complete data loading, training, and evaluation logic.

Usage:
    Local: python train.py --data_dir sample-data --epochs 5
    SageMaker: Automatically detects environment and uses SM_CHANNEL_* paths
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from transformers import (
    AutoModelForImageClassification,
    AutoFeatureExtractor,
    AutoConfig,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class VLMDataset(Dataset):
    """
    Dataset class for Vision Language Model training.
    Supports COCO-format annotations and works with both local and S3 data.
    """

    def __init__(
        self,
        image_dir: str,
        annotation_file: str,
        feature_extractor,
    ):
        """
        Initialize dataset.

        Args:
            image_dir: Directory containing images
            annotation_file: Path to COCO-format JSON annotation file
            feature_extractor: Hugging Face feature extractor
        """
        self.image_dir = Path(image_dir)
        self.feature_extractor = feature_extractor

        # Load annotations
        logger.info("Loading annotations from %s", annotation_file)
        with open(annotation_file, "r") as f:
            self.coco_data = json.load(f)

        # Create mappings
        self.images = self.coco_data["images"]
        self.annotations = {
            ann["image_id"]: ann for ann in self.coco_data["annotations"]
        }
        self.categories = {
            cat["id"]: cat["name"] for cat in self.coco_data["categories"]
        }

        logger.info(
            "Loaded %d images with %d categories",
            len(self.images),
            len(self.categories),
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        img_info = self.images[idx]
        img_id = img_info["id"]
        img_filename = img_info["file_name"]

        # Load image
        img_path = self.image_dir / img_filename
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.error(f"Error loading {img_path}: {e}")
            image = Image.new("RGB", (224, 224), color="gray")

        # Get label
        annotation = self.annotations.get(img_id, {})
        category_id = annotation.get("category_id", 0)

        # Preprocess image
        inputs = self.feature_extractor(image, return_tensors="pt")

        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "labels": torch.tensor(category_id, dtype=torch.long),
        }


class VLModel(pl.LightningModule):
    """Vision Language Model for fine-tuning."""

    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224",
        num_labels: int = 3,
        learning_rate: float = 2e-5,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate

        # Load model
        config = AutoConfig.from_pretrained(model_name)
        config.num_labels = num_labels

        logger.info("Loading model: %s", model_name)
        self.model = AutoModelForImageClassification.from_pretrained(
            model_name,
            config=config,
            ignore_mismatched_sizes=True,
        )
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_name
        )

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values)

    def training_step(self, batch, batch_idx):
        outputs = self.model(
            pixel_values=batch["pixel_values"],
            labels=batch["labels"],
        )
        loss = outputs.loss

        # Calculate accuracy
        preds = torch.argmax(outputs.logits, dim=1)
        accuracy = (preds == batch["labels"]).float().mean()

        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        self.log("train_accuracy", accuracy, prog_bar=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        outputs = self.model(
            pixel_values=batch["pixel_values"],
            labels=batch["labels"],
        )
        loss = outputs.loss

        # Calculate accuracy
        preds = torch.argmax(outputs.logits, dim=1)
        accuracy = (preds == batch["labels"]).float().mean()

        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        self.log("val_accuracy", accuracy, prog_bar=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


def is_sagemaker_environment() -> bool:
    """Check if running in SageMaker training environment."""
    return "SM_CHANNEL_TRAIN" in os.environ


def get_data_paths(args) -> Tuple[str, str, str, str]:
    """Get data paths based on environment (local or SageMaker)."""
    if is_sagemaker_environment():
        logger.info("Running in SageMaker environment")
        train_dir = os.environ["SM_CHANNEL_TRAIN"]
        val_dir = os.environ.get("SM_CHANNEL_VAL", train_dir)

        train_img_dir = os.path.join(train_dir, "images", "train")
        train_ann_file = os.path.join(train_dir, "annotations", "train.json")
        val_img_dir = os.path.join(val_dir, "images", "val")
        val_ann_file = os.path.join(val_dir, "annotations", "val.json")
    else:
        logger.info("Running in local environment")
        data_dir = args.data_dir
        train_img_dir = os.path.join(data_dir, "images", "train")
        train_ann_file = os.path.join(data_dir, "annotations", "train.json")
        val_img_dir = os.path.join(data_dir, "images", "val")
        val_ann_file = os.path.join(data_dir, "annotations", "val.json")

    return train_img_dir, train_ann_file, val_img_dir, val_ann_file


def main():
    parser = argparse.ArgumentParser(description="Train Vision Language Model")

    # Data arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        default="sample-data",
        help="Root directory with images/ and annotations/",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="google/vit-base-patch16-224",
        help="Pre-trained model from Hugging Face",
    )
    parser.add_argument(
        "--num_labels",
        type=int,
        default=3,
        help="Number of classification labels",
    )

    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of epochs",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=8,
        help="Training batch size",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Data loading workers",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Output directory for checkpoints",
    )

    args = parser.parse_args()

    logger.info("Training arguments:")
    for arg, value in vars(args).items():
        logger.info("%s: %s", arg, value)

    # Get data paths
    (
        train_img_dir,
        train_ann_file,
        val_img_dir,
        val_ann_file,
    ) = get_data_paths(args)

    # Initialize model
    logger.info("Initializing model...")
    model = VLModel(
        model_name=args.model_name,
        num_labels=args.num_labels,
        learning_rate=args.learning_rate,
    )

    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = VLMDataset(
        train_img_dir,
        train_ann_file,
        model.feature_extractor,
    )
    val_dataset = VLMDataset(
        val_img_dir,
        val_ann_file,
        model.feature_extractor,
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.train_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    logger.info(
        "Train: %d samples, %d batches",
        len(train_dataset),
        len(train_loader),
    )
    logger.info(
        "Val: %d samples, %d batches",
        len(val_dataset),
        len(val_loader),
    )

    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.output_dir,
        filename="vlm-{epoch:02d}-{val_loss:.2f}",
        save_top_k=3,
        monitor="val_loss",
        mode="min",
    )

    early_stop_callback = EarlyStopping(
        monitor="val_loss", patience=3, mode="min", verbose=True
    )

    # Setup trainer
    logger.info("Setting up trainer...")
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        precision="16-mixed",
        callbacks=[checkpoint_callback, early_stop_callback],
        log_every_n_steps=10,
    )

    # Train model
    logger.info("Starting training...")
    trainer.fit(model, train_loader, val_loader)

    # Save final model
    model_dir = os.environ.get(
        "SM_MODEL_DIR",
        os.path.join(args.output_dir, "final_model"),
    )
    os.makedirs(model_dir, exist_ok=True)
    model.model.save_pretrained(model_dir)
    model.feature_extractor.save_pretrained(model_dir)

    logger.info("✓ Training completed! Model saved to %s", model_dir)
    logger.info("Best val_loss: %.4f", checkpoint_callback.best_model_score)


if __name__ == "__main__":
    main()
