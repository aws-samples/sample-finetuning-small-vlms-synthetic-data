# Code Examples

This directory contains working code examples for each module of the VLM fine-tuning workshop.

**📝 Note:** Code directories use underscores (`module_1/`) for Python import compatibility, while documentation files use hyphens (`module-1-environment-setup.md`) for readability. Both refer to the same modules.

---

## 📁 Directory Structure

```
code-examples/
├── module_1/          # Environment Setup (corresponds to module-1-environment-setup.md)
├── module_2/          # Dataset Preparation & Auto-labeling (module-2-dataset-preparation.md)
├── module_3/          # Synthetic Data Generation (module-3-synthetic-data-generation.md)
├── module_4/          # Model Training (module-4-model-training.md)
└── module_5/          # Model Deployment (module-5-model-deployment.md)
```

---

## 🚀 Quick Start

### Test Everything Works:
```bash
# 1. Validate environment
python code-examples/module_1/setup_validation.py

# 2. Generate sample data
python scripts/generate_sample_images.py

# 3. Train locally
python code-examples/module_4/train.py --data_dir sample-data --epochs 2
```

---

## 📚 Module-by-Module Guide

### Module 1: Environment Setup

**File:** `module_1/setup_validation.py`

**Purpose:** Validate that your environment is correctly configured

**Usage:**
```bash
python code-examples/module_1/setup_validation.py
```

**What it checks:**
- Python packages installed
- AWS credentials configured
- SageMaker session works
- FiftyOne installed

---

### Module 2: Dataset Preparation

**Files:**
- `module_2/auto_label_with_nova.py` - Complete Nova Pro integration (400+ lines)
- `module_2/auto_label_dataset.py` - Simplified wrapper

**Purpose:** Automatically label images using Amazon Nova Pro

**Usage:**
```bash
# Full-featured version
python code-examples/module_2/auto_label_with_nova.py \
    --dataset your_dataset \
    --prompt "Analyze this image and describe the safety level" \
    --region us-east-1 \
    --max-samples 10

# Simplified version
python code-examples/module_2/auto_label_dataset.py \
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

### Module 3: Cosmos Drive Dreams Synthetic Data

**Files:**
- `module_3/cosmos_dreams_download.py` - Download dataset from HuggingFace
- `module_3/cosmos_dreams_generate.py` - Generate synthetic data with Cosmos-Transfer1
- `module_3/cosmos_dreams_to_fiftyone.py` - Convert to FiftyOne format

**Purpose:** Download and work with NVIDIA Cosmos-Drive-Dreams AV dataset

**Usage:**

**Download dataset:**
```bash
python code-examples/module_3/cosmos_dreams_download.py \
    --num-clips 10 \
    --output-dir data/cosmos_dreams/raw \
    --include-lidar
```

**Convert to FiftyOne:**
```bash
python code-examples/module_3/cosmos_dreams_to_fiftyone.py \
    --input-dir data/cosmos_dreams/raw \
    --dataset-name cosmos_dreams_sample \
    --launch-app
```

**Generate synthetic data (requires Cosmos-Transfer1 setup):**
```bash
python code-examples/module_3/cosmos_dreams_generate.py \
    --hdmap-dir data/cosmos_dreams/raw/3d_lanelines \
    --lidar-dir data/cosmos_dreams/raw/lidar_raw \
    --output-dir data/cosmos_dreams/synthetic \
    --num-frames 100
```

**Features:**
- Download real-world AV data from HuggingFace
- Multimodal data (RGB, HDMap, LiDAR)
- Convert to FiftyOne for visualization
- Generate synthetic variations with Cosmos-Transfer1
- Zero simulator setup required for download

**Requirements:**
- HuggingFace account with dataset access
- `huggingface_hub` and `fiftyone` packages
- (Optional) Cosmos-Transfer1 for synthetic generation

**Note:** See `module_3/README.md` for detailed documentation and references.

---

### Module 4: Model Training

**File:** `module_4/train_qwen_vl.py` (584 lines, production-ready)

**Purpose:** Fine-tune Qwen Vision Language Models (Qwen2.5-VL, Qwen3-VL) with LoRA

**Usage:**

**Local training:**
```bash
python code-examples/module_4/train_qwen_vl.py \
    --train_file data/train.json \
    --eval_file data/val.json \
    --image_root data \
    --output_dir outputs/qwen_vl_lora \
    --num_train_epochs 1 \
    --compute_dtype fp16 \
    --attn_implementation eager
```

**Dataset format:**
```json
[
  {
    "image": "images/000001.jpg",
    "conversations": [
      {"from": "human", "value": "<image>\nDescribe the scene."},
      {"from": "gpt", "value": "A car is driving through an intersection."}
    ]
  }
]
```

**SageMaker training:**
See `notebooks/production-pipeline.ipynb` for the complete, self-contained production example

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

**File:** `module_5/inference.py`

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
python code-examples/module_1/setup_validation.py

# Module 2 (requires AWS Bedrock access)
python code-examples/module_2/auto_label_dataset.py --dataset test --max-samples 5

# Module 4 (requires sample data)
python code-examples/module_4/train.py --data_dir sample-data --epochs 1
```

### Test End-to-End:
```bash
# 1. Generate sample data
python scripts/generate_sample_images.py

# 2. Train model
python code-examples/module_4/train.py --data_dir sample-data --epochs 2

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
python code-examples/module_4/train.py --data_dir sample-data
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
