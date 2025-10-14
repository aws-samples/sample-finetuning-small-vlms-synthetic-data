"""
Module 4: Model Training - Complete Training Script with Data Loader

This script works both locally and on SageMaker Training Jobs.
It includes complete data loading, training, and evaluation logic.
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from transformers import (
    AutoModelForImageClassification,
    AutoFeatureExtractor,
    AutoConfig
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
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
        max_samples: int = None
    ):
        """
        Initialize dataset.
        
        Args:
            image_dir: Directory containing images
            annotation_file: Path to COCO-format JSON annotation file
            feature_extractor: Hugging Face feature extractor
            max_samples: Maximum number of samples to load (for testing)
        """
        self.image_dir = Path(image_dir)
        self.feature_extractor = feature_extractor
        
        # Load annotations
        logger.info(f"Loading annotations from {annotation_file}")
        with open(annotation_file, 'r') as f:
            self.coco_data = json.load(f)
        
        # Create mappings
        self.images = self.coco_data['images']
        self.annotations = {
            ann['image_id']: ann 
            for ann in self.coco_data['annotations']
        }
        self.categories = {
            cat['id']: cat['name'] 
            for cat in self.coco_data['categories']
        }
        self.category_to_id = {
            cat['name']: cat['id'] 
            for cat in self.coco_data['categories']
        }
        
        # Limit samples if specified
        if max_samples:
            self.images = self.images[:max_samples]
        
        logger.info(f"Loaded {len(self.images)} images with {len(self.categories)} categories")
        logger.info(f"Categories: {list(self.categories.values())}")
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            Dictionary with 'pixel_values' and 'labels'
        """
        # Get image info
        img_info = self.images[idx]
        img_id = img_info['id']
        img_filename = img_info['file_name']
        
        # Load image
        img_path = self.image_dir / img_filename
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.error(f"Error loading image {img_path}: {e}")
            # Return a blank image as fallback
            image = Image.new('RGB', (224, 224), color='gray')
        
        # Get annotation
        annotation = self.annotations.get(img_id, {})
        category_id = annotation.get('category_id', 0)
        
        # Preprocess image
        inputs = self.feature_extractor(image, return_tensors="pt")
        
        # Return sample
        return {
            'pixel_values': inputs['pixel_values'].squeeze(0),
            'labels': torch.tensor(category_id, dtype=torch.long)
        }


class VLModel(pl.LightningModule):
    """
    Vision Language Model for fine-tuning.
    Supports various pre-trained models from Hugging Face.
    """
    
    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224",
        num_labels: int = 3,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_steps: int = 500
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        
        # Load model configuration
        config = AutoConfig.from_pretrained(model_name)
        config.num_labels = num_labels
        
        # Load model
        logger.info(f"Loading model: {model_name}")
        self.model = AutoModelForImageClassification.from_pretrained(
            model_name,
            config=config,
            ignore_mismatched_sizes=True
        )
        
        # Load feature extractor
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        
        # Metrics
        self.train_acc = []
        self.val_acc = []
    
    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values)
    
    def training_step(self, batch, batch_idx):
        """Training step."""
        pixel_values = batch['pixel_values']
        labels = batch['labels']
        
        outputs = self.model(pixel_values=pixel_values, labels=labels)
        loss = outputs.loss
        logits = outputs.logits
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        accuracy = (preds == labels).float().mean()
        
        # Log metrics
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log('train_accuracy', accuracy, prog_bar=True, on_step=False, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step."""
        pixel_values = batch['pixel_values']
        labels = batch['labels']
        
        outputs = self.model(pixel_values=pixel_values, labels=labels)
        loss = outputs.loss
        logits = outputs.logits
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        accuracy = (preds == labels).float().mean()
        
        # Log metrics
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log('val_accuracy', accuracy, prog_bar=True, on_step=False, on_epoch=True)
        
        return {'val_loss': loss, 'val_accuracy': accuracy}
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch'
            }
        }


def is_sagemaker_environment() -> bool:
    """Check if running in SageMaker training environment."""
    return 'SM_CHANNEL_TRAIN' in os.environ


def get_data_paths(args) -> Tuple[str, str, str, str]:
    """
    Get data paths based on environment (local or SageMaker).
    
    Returns:
        Tuple of (train_img_dir, train_ann_file, val_img_dir, val_ann_file)
    """
    if is_sagemaker_environment():
        logger.info("Running in SageMaker environment")
        # SageMaker provides data via channels
        train_dir = os.environ['SM_CHANNEL_TRAIN']
        val_dir = os.environ.get('SM_CHANNEL_VAL', train_dir)
        
        train_img_dir = os.path.join(train_dir, 'images', 'train')
        train_ann_file = os.path.join(train_dir, 'annotations', 'train.json')
        val_img_dir = os.path.join(val_dir, 'images', 'val')
        val_ann_file = os.path.join(val_dir, 'annotations', 'val.json')
    else:
        logger.info("Running in local environment")
        # Local development
        data_dir = args.data_dir
        train_img_dir = os.path.join(data_dir, 'images', 'train')
        train_ann_file = os.path.join(data_dir, 'annotations', 'train.json')
        val_img_dir = os.path.join(data_dir, 'images', 'val')
        val_ann_file = os.path.join(data_dir, 'annotations', 'val.json')
    
    # Validate paths exist
    for path in [train_img_dir, train_ann_file, val_img_dir, val_ann_file]:
        if not os.path.exists(path):
            logger.warning(f"Path does not exist: {path}")
    
    return train_img_dir, train_ann_file, val_img_dir, val_ann_file


def create_data_loaders(
    train_img_dir: str,
    train_ann_file: str,
    val_img_dir: str,
    val_ann_file: str,
    feature_extractor,
    batch_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create datasets
    train_dataset = VLMDataset(
        image_dir=train_img_dir,
        annotation_file=train_ann_file,
        feature_extractor=feature_extractor
    )
    
    val_dataset = VLMDataset(
        image_dir=val_img_dir,
        annotation_file=val_ann_file,
        feature_extractor=feature_extractor
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    logger.info(f"Created data loaders:")
    logger.info(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    logger.info(f"  Val: {len(val_dataset)} samples, {len(val_loader)} batches")
    
    return train_loader, val_loader


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(
        description='Train Vision Language Model for safety classification'
    )
    
    # Data arguments
    parser.add_argument(
        '--data_dir',
        type=str,
        default='sample-data',
        help='Root directory containing images/ and annotations/ folders'
    )
    
    # Model arguments
    parser.add_argument(
        '--model_name',
        type=str,
        default='google/vit-base-patch16-224',
        help='Pre-trained model name from Hugging Face'
    )
    parser.add_argument(
        '--num_labels',
        type=int,
        default=3,
        help='Number of classification labels'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=10,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--train_batch_size',
        type=int,
        default=8,
        help='Training batch size'
    )
    parser.add_argument(
        '--eval_batch_size',
        type=int,
        default=16,
        help='Evaluation batch size'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=2e-5,
        help='Learning rate'
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=0.01,
        help='Weight decay'
    )
    parser.add_argument(
        '--warmup_steps',
        type=int,
        default=500,
        help='Number of warmup steps'
    )
    
    # System arguments
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./outputs',
        help='Output directory for model checkpoints'
    )
    
    args = parser.parse_args()
    
    # Log arguments
    logger.info("Training arguments:")
    for arg, value in vars(args).items():
        logger.info(f"  {arg}: {value}")
    
    # Get data paths
    train_img_dir, train_ann_file, val_img_dir, val_ann_file = get_data_paths(args)
    
    # Initialize model
    logger.info("Initializing model...")
    model = VLModel(
        model_name=args.model_name,
        num_labels=args.num_labels,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps
    )
    
    # Create data loaders
    logger.info("Creating data loaders...")
    train_loader, val_loader = create_data_loaders(
        train_img_dir=train_img_dir,
        train_ann_file=train_ann_file,
        val_img_dir=val_img_dir,
        val_ann_file=val_ann_file,
        feature_extractor=model.feature_extractor,
        batch_size=args.train_batch_size,
        num_workers=args.num_workers
    )
    
    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.output_dir,
        filename='vlm-{epoch:02d}-{val_loss:.2f}',
        save_top_k=3,
        monitor='val_loss',
        mode='min'
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=3,
        mode='min',
        verbose=True
    )
    
    # Setup trainer
    logger.info("Setting up trainer...")
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator='auto',
        devices=1,
        precision='16-mixed',
        callbacks=[checkpoint_callback, early_stop_callback],
        log_every_n_steps=10,
        enable_progress_bar=True
    )
    
    # Train model
    logger.info("Starting training...")
    trainer.fit(model, train_loader, val_loader)
    
    # Save final model
    if is_sagemaker_environment():
        model_dir = os.environ['SM_MODEL_DIR']
    else:
        model_dir = os.path.join(args.output_dir, 'final_model')
    
    os.makedirs(model_dir, exist_ok=True)
    model.model.save_pretrained(model_dir)
    model.feature_extractor.save_pretrained(model_dir)
    
    logger.info(f"✓ Training completed! Model saved to {model_dir}")
    
    # Print final metrics
    logger.info("\nFinal Metrics:")
    logger.info(f"  Best val_loss: {checkpoint_callback.best_model_score:.4f}")
    logger.info(f"  Best model path: {checkpoint_callback.best_model_path}")


if __name__ == '__main__':
    main()
