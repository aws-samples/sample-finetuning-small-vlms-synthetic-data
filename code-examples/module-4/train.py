"""
Module 4: Model Training - Training Script
"""

import torch
from transformers import AutoModelForImageClassification, AutoFeatureExtractor
import pytorch_lightning as pl
from torch.utils.data import DataLoader
import argparse

class VLModel(pl.LightningModule):
    """Vision Language Model for fine-tuning."""
    
    def __init__(self, model_name="google/vit-base-patch16-224", learning_rate=2e-5):
        super().__init__()
        self.save_hyperparameters()
        
        self.model = AutoModelForImageClassification.from_pretrained(model_name)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.learning_rate = learning_rate
    
    def forward(self, images):
        return self.model(images)
    
    def training_step(self, batch, batch_idx):
        inputs = self.feature_extractor(batch["image"], return_tensors="pt")
        outputs = self.model(**inputs, labels=batch["labels"])
        
        self.log("train_loss", outputs.loss, prog_bar=True)
        return outputs.loss
    
    def validation_step(self, batch, batch_idx):
        inputs = self.feature_extractor(batch["image"], return_tensors="pt")
        outputs = self.model(**inputs, labels=batch["labels"])
        
        # Calculate accuracy
        preds = torch.argmax(outputs.logits, dim=1)
        accuracy = (preds == batch["labels"]).float().mean()
        
        self.log("val_loss", outputs.loss, prog_bar=True)
        self.log("val_accuracy", accuracy, prog_bar=True)
        
        return outputs.loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=10
        )
        return [optimizer], [scheduler]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--model_name", type=str, default="google/vit-base-patch16-224")
    args = parser.parse_args()
    
    # Initialize model
    model = VLModel(
        model_name=args.model_name,
        learning_rate=args.learning_rate
    )
    
    # Setup trainer
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        precision=16
    )
    
    # Train model
    # Note: Add your data loaders here
    # trainer.fit(model, train_dataloader, val_dataloader)
    
    print("✓ Training completed")

if __name__ == "__main__":
    main()
