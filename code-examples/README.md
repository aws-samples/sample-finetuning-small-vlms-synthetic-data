# Code Examples

This directory contains working code examples for each module of the VLM fine-tuning workshop.

---

## 📁 Directory Structure

```
code-examples/
├── module-1/          # Environment Setup
├── module-2/          # Dataset Preparation & Auto-labeling
├── module-3/          # Synthetic Data Generation
├── module-4/          # Model Training
└── module-5/          # Model Deployment
```

---

## 🚀 Quick Start

### Test Everything Works:
```bash
# 1. Validate environment
python code-examples/module-1/setup_validation.py

# 2. Generate sample data
python scripts/generate_sample_images.py

# 3. Train locally
python code-examples/module-4/train.py --data_dir sample-data --epochs 2
```

---

## 📚 Module-by-Module Guide

### Module 1: Environment Setup

**File:** `module-1/setup_validation.py`

**Purpose:** Validate that your environment is correctly configured

**Usage:**
```bash
python code-examples/module-1/setup_validation.py
```

**What it checks:**
- Python packages installed
- AWS credentials configured
- SageMaker session works
- FiftyOne installed

---

### Module 2: Dataset Preparation

**Files:**
- `module-2/auto_label_with_nova.py` - Complete Nova Pro integration (400+ lines)
- `module-2/auto_label_dataset.py` - Simplified wrapper

**Purpose:** Automatically label images using Amazon Nova Pro

**Usage:**
```bash
# Full-featured version
python code-examples/module-2/auto_label_with_nova.py \
    --dataset your_dataset \
    --prompt "Analyze this image and describe the safety level" \
    --region us-east-1 \
    --max-samples 10

# Simplified version
python code-examples/module-2/auto_label_dataset.py \
    --dataset your_dataset \
    --prompt "Describe the safety level"
```

**Features:**
- AWS Bedrock integration
- Automatic retry logic
- Cost tracking
- Rate limiting handling
- Label conversion utilities

**Requirements:**
- AWS Bedrock access to Nova Pro
- FiftyOne dataset created
- AWS credentials configured

---

### Module 3: Synthetic Data Generation

**File:** `module-3/generate_synthetic_data.py`

**Purpose:** Generate synthetic training data using NVIDIA Omniverse

**Usage:**
```python
from code_examples.module_3.generate_synthetic_data import generate_dataset

generate_dataset(
    asset_path="s3://your-bucket/assets/model.usd",
    output_dir="s3://your-bucket/synthetic_data",
    num_frames=1000
)
```

**Requirements:**
- NVIDIA Omniverse installed
- GPU instance (g4dn.xlarge or better)
- Docker with GPU support

**Note:** This requires significant setup. See Module 3 documentation for details.

---

### Module 4: Model Training

**File:** `module-4/train.py` (273 lines, production-ready)

**Purpose:** Train Vision Language Models locally or on SageMaker

**Usage:**

**Local training:**
```bash
python code-examples/module-4/train.py \
    --data_dir sample-data \
    --epochs 10 \
    --train_batch_size 8 \
    --learning_rate 2e-5 \
    --model_name google/vit-base-patch16-224
```

**SageMaker training:**
See `notebooks/module-4-training.ipynb` for complete example

**Features:**
- Complete VLMDataset class with COCO format support
- Hybrid local/SageMaker environment detection
- Automatic error handling
- Model checkpointing
- Early stopping
- Progress tracking
- Cost estimation

**Key Parameters:**
- `--data_dir`: Root directory with images/ and annotations/
- `--epochs`: Number of training epochs (default: 10)
- `--train_batch_size`: Batch size (default: 8, reduce if OOM)
- `--learning_rate`: Learning rate (default: 2e-5)
- `--model_name`: Hugging Face model name
- `--num_labels`: Number of classification categories (default: 3)
- `--output_dir`: Where to save checkpoints (default: ./outputs)

**Environment Detection:**
The script automatically detects if it's running:
- Locally (uses `--data_dir` argument)
- On SageMaker (uses `SM_CHANNEL_TRAIN` environment variable)

---

### Module 5: Model Deployment

**File:** `module-5/inference.py`

**Purpose:** Inference script for SageMaker endpoints

**Usage:**
This script is used by SageMaker when deploying models. It defines:
- `model_fn()` - Load model
- `input_fn()` - Deserialize input
- `predict_fn()` - Run inference
- `output_fn()` - Serialize output

**Deployment:**
See Module 5 documentation for deploying to SageMaker endpoints.

---

## 🔧 Common Patterns

### Error Handling
All scripts include comprehensive error handling:
```python
try:
    # Operation
except SpecificError as e:
    logger.error(f"Helpful message: {e}")
    # Fallback or retry
```

### Logging
All scripts use Python logging:
```python
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("Informational message")
logger.warning("Warning message")
logger.error("Error message")
```

### Configuration
Scripts accept command-line arguments:
```python
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--param', type=str, default='value')
args = parser.parse_args()
```

---

## 📊 Data Formats

### COCO Format (Used by training script)
```json
{
  "images": [
    {"id": 1, "file_name": "image.jpg", "width": 640, "height": 480}
  ],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 0, "caption": "Description"}
  ],
  "categories": [
    {"id": 0, "name": "safe"},
    {"id": 1, "name": "caution"},
    {"id": 2, "name": "danger"}
  ]
}
```

### Directory Structure (Expected by training script)
```
data_dir/
├── images/
│   ├── train/
│   │   ├── image_001.jpg
│   │   └── ...
│   ├── val/
│   └── test/
└── annotations/
    ├── train.json
    ├── val.json
    └── test.json
```

---

## 🧪 Testing

### Test Individual Scripts:
```bash
# Module 1
python code-examples/module-1/setup_validation.py

# Module 2 (requires AWS Bedrock access)
python code-examples/module-2/auto_label_dataset.py --dataset test --max-samples 5

# Module 4 (requires sample data)
python code-examples/module-4/train.py --data_dir sample-data --epochs 1
```

### Test End-to-End:
```bash
# 1. Generate sample data
python scripts/generate_sample_images.py

# 2. Train model
python code-examples/module-4/train.py --data_dir sample-data --epochs 2

# 3. Verify model saved
ls outputs/final_model/
```

---

## 💡 Tips

1. **Start with sample data:** Use `sample-data/` before your own data
2. **Test locally first:** Debug faster without AWS costs
3. **Use small batches:** Reduce `--train_batch_size` if you get OOM errors
4. **Monitor costs:** Check AWS billing dashboard regularly
5. **Save checkpoints:** Training can be resumed if interrupted
6. **Use verbose logging:** Add `--verbose` for debugging

---

## 🐛 Troubleshooting

### Import Errors
```bash
pip install -r requirements.txt
```

### CUDA/GPU Errors
```bash
# Train on CPU instead
python code-examples/module-4/train.py --data_dir sample-data
```

### Data Not Found
```bash
# Generate sample data
python scripts/generate_sample_images.py

# Verify structure
ls sample-data/images/train/
ls sample-data/annotations/train.json
```

### AWS Errors
```bash
# Verify credentials
aws sts get-caller-identity

# Check region
echo $AWS_DEFAULT_REGION
```

For more help, see `docs/TROUBLESHOOTING.md`

---

## 📖 Additional Resources

- **Module Documentation:** `modules/module-X-*.md`
- **Jupyter Notebooks:** `notebooks/`
- **Sample Data:** `sample-data/`
- **Helper Scripts:** `scripts/`
- **Configuration:** `config/`

---

## 🤝 Contributing

When adding new code examples:
1. Follow existing code style
2. Add comprehensive error handling
3. Include docstrings
4. Add logging
5. Update this README
6. Test thoroughly

---

**Questions?** Check `docs/FAQ.md` or `docs/TROUBLESHOOTING.md`
