# Module 3 Update: Omniverse → Cosmos-Drive-Dreams

## Summary of Changes

This document summarizes all changes made to replace NVIDIA Omniverse/Replicator references with NVIDIA Cosmos-Drive-Dreams throughout the repository.

---

## 📁 New Files Created

### `code-examples/module_3/cosmos_dreams_download.py`
- **Purpose**: Download Cosmos-Drive-Dreams dataset from HuggingFace
- **Features**: Downloads 5-20 clips, supports RGB + LiDAR, validates structure
- **Status**: ✅ New file

### `code-examples/module_3/cosmos_dreams_generate.py`
- **Purpose**: Lightweight introduction to Cosmos-Transfer1 synthetic generation
- **Features**: Shows workflow structure, references official repos
- **Status**: ✅ New file

### `code-examples/module_3/cosmos_dreams_to_fiftyone.py`
- **Purpose**: Convert downloaded data to FiftyOne format
- **Features**: Loads captions, object info, creates dataset, exports to COCO
- **Status**: ✅ New file

### `code-examples/module_3/README.md`
- **Purpose**: Comprehensive documentation for Module 3
- **Sections**: 
  - Section A: What is Cosmos Drive Dreams
  - Section B: How to Download Data
  - Section C: How Cosmos Generation Works
  - Section D: Convert to FiftyOne
  - Section E: Use Output in Module 4 Training
- **Status**: ✅ New file

---

## 📝 Files Modified

### 1. `README.md`

#### Before:
```markdown
This workshop teaches you how to fine-tune and deploy Small Vision Language Models (VLMs) using AWS, NVIDIA Omniverse & Voxel51 services.
- Generate synthetic training data using NVIDIA Omniverse *(Modules only)*
- Includes synthetic data generation with NVIDIA Omniverse (not covered in notebooks)
1. **Data Generation** → NVIDIA Omniverse creates synthetic datasets
| [Module 3](modules/module-3-synthetic-data-generation.md) | **Synthetic Data with NVIDIA Omniverse** | 45 min |
> 💡 **Note:** Module 3 (Synthetic Data Generation with NVIDIA Omniverse) is only covered in the modules, not in the notebooks.
```

#### After:
```markdown
This workshop teaches you how to fine-tune and deploy Small Vision Language Models (VLMs) using AWS, NVIDIA Cosmos-Drive-Dreams & Voxel51 services.
- Download and generate synthetic AV training data using NVIDIA Cosmos-Drive-Dreams *(Modules only)*
- Includes synthetic data generation with NVIDIA Cosmos-Drive-Dreams (not covered in notebooks)
1. **Data Generation** → NVIDIA Cosmos-Drive-Dreams provides real-world AV data and synthetic generation
| [Module 3](modules/module-3-synthetic-data-generation.md) | **Synthetic Data with Cosmos-Drive-Dreams** | 45 min |
> 💡 **Note:** Module 3 (Synthetic Data Generation with Cosmos-Drive-Dreams) is only covered in the modules, not in the notebooks.
```

---

### 2. `modules/module-3-synthetic-data-generation.md`

#### Before:
- 400+ lines focused on:
  - EC2 instance setup for Omniverse
  - Docker container setup
  - NVIDIA Container Toolkit installation
  - Omniverse Replicator container pull
  - Python script using `omni.replicator`
  - Complex EC2/Docker workflow

#### After:
- ~200 lines focused on:
  - HuggingFace account setup
  - Downloading Cosmos-Drive-Dreams dataset
  - Converting to FiftyOne format
  - Optional Cosmos-Transfer1 generation (lightweight intro)
  - Integration with Module 4
  - **Zero simulator setup required for download**

**Key Changes:**
- Removed: EC2 instance setup, Docker containers, NGC account
- Added: HuggingFace account, dataset download, FiftyOne conversion
- Simplified: From complex infrastructure setup to simple download workflow

---

### 3. `docs/ARCHITECTURE.md`

#### Before:
```markdown
This document provides a detailed overview of the architecture for fine-tuning Small Vision Language Models using AWS services, NVIDIA Omniverse, and Voxel51 FiftyOne.

#### NVIDIA Omniverse
- **Purpose**: Generate photorealistic synthetic training data
- **Components**:
  - Replicator SDK for data generation
  - USD scene composition
  - Randomization engine
- **Output**: Labeled synthetic images with ground truth

Synthetic Data → Omniverse → S3 → Merge → Training Dataset

- [NVIDIA Omniverse Replicator](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator.html)
```

#### After:
```markdown
This document provides a detailed overview of the architecture for fine-tuning Small Vision Language Models using AWS services, NVIDIA Cosmos-Drive-Dreams, and Voxel51 FiftyOne.

#### NVIDIA Cosmos-Drive-Dreams
- **Purpose**: Download real-world AV data and generate photorealistic synthetic training data
- **Components**:
  - Cosmos-Drive-Dreams dataset (HuggingFace)
  - Cosmos-Transfer1 models for synthetic generation
  - Multimodal conditioning (HDMap, LiDAR, segmentation)
  - Video diffusion models
- **Output**: Real-world AV data and labeled synthetic images/videos with ground truth

Synthetic Data → Cosmos-Drive-Dreams → S3 → Merge → Training Dataset

- [NVIDIA Cosmos-Drive-Dreams](https://github.com/nv-tlabs/Cosmos-Drive-Dreams)
- [Cosmos-Transfer1](https://github.com/nvidia-cosmos/cosmos-transfer1)
```

**Architecture Diagram Updated:**
```
Before: │  Omniverse     │
After:  │ Cosmos-Drive-  │
        │    Dreams      │
```

---

### 4. `docs/GLOSSARY.md`

#### Before:
```markdown
**Omniverse**  
NVIDIA's platform for 3D simulation and collaboration, used in this workshop for generating synthetic training data.

**Replicator**  
NVIDIA Omniverse component for generating synthetic data with automatic labeling.
```

#### After:
```markdown
**Cosmos-Drive-Dreams**  
NVIDIA's autonomous vehicle dataset and synthetic data generation toolkit, used in this workshop for downloading real-world AV data and generating synthetic training data.

**Cosmos-Transfer1**  
NVIDIA's world-to-world transfer model for generating realistic synthetic video from multimodal conditional inputs (HDMap, LiDAR, etc.). Used in Cosmos-Drive-Dreams for synthetic data generation.
```

---

### 5. `CONSOLE_LINKS.md`

#### Before:
```markdown
### NVIDIA NGC
- 🔗 [Omniverse Containers](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/omniverse/containers/replicator)
- 🔗 [Isaac Sim Containers](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim)

### NVIDIA Omniverse
- 🔗 [Omniverse Home](https://www.nvidia.com/en-us/omniverse/)
- 🔗 [Omniverse Documentation](https://docs.omniverse.nvidia.com/)
- 🔗 [Replicator Documentation](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator.html)
- 🔗 [Isaac Sim Documentation](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html) ⭐ **Module 3**
```

#### After:
```markdown
### NVIDIA NGC
- 🔗 [NGC Home](https://ngc.nvidia.com/) ⭐ **Create account** (Optional - for Cosmos-Transfer1 models)
- 🔗 [NGC API Key](https://ngc.nvidia.com/setup/api-key) ⭐ **Generate API key** (Optional)
- 🔗 [NGC Catalog](https://catalog.ngc.nvidia.com/)

### NVIDIA Cosmos-Drive-Dreams
- 🔗 [Cosmos-Drive-Dreams Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams) ⭐ **Module 3 - Request Access**
- 🔗 [Cosmos-Drive-Dreams Toolkit](https://github.com/nv-tlabs/Cosmos-Drive-Dreams) ⭐ **Module 3**
- 🔗 [Cosmos-Transfer1 Repository](https://github.com/nvidia-cosmos/cosmos-transfer1) ⭐ **Module 3 - Synthetic Generation**
- 🔗 [Cosmos-Transfer1 Research](https://research.nvidia.com/labs/dir/cosmos-transfer1)
```

---

### 6. `BEFORE_YOU_BEGIN.md`

#### Before:
```markdown
> 💡 **Note:** If you're using the **hands-on notebooks**, you can skip synthetic data generation setup. The notebooks use pre-generated sample data. Synthetic data generation with NVIDIA Omniverse is only covered in **Module 3** for those following the informational modules.

- [ ] **NGC account** - Required only for synthetic data generation (Module 3 - not in notebooks)

## Create NVIDIA NGC Account

**Required for:** Module 3 (Synthetic Data Generation with Omniverse) - **Optional for notebooks**

### Step-by-Step:
1. **Go to NGC**
   - 🔗 [https://ngc.nvidia.com/](https://ngc.nvidia.com/)
   ...
5. **Save API Key** ⚠️ IMPORTANT
   - Copy the API key shown
   - **Format:** `nvapi-xxx...`
   - ⚠️ **You can only see it once!**
   - Save in password manager or secure note
   - You'll need this in Module 3

### What is NGC?
- NVIDIA GPU Cloud
- Container registry for GPU-optimized software
- Free to create account
- Required to pull Omniverse containers
```

#### After:
```markdown
> 💡 **Note:** If you're using the **hands-on notebooks**, you can skip synthetic data generation setup. The notebooks use pre-generated sample data. Synthetic data generation with NVIDIA Cosmos-Drive-Dreams is only covered in **Module 3** for those following the informational modules.

- [ ] **HuggingFace account** - Required for downloading Cosmos-Drive-Dreams dataset (Module 3 - not in notebooks)

## Create HuggingFace Account and Request Dataset Access

**Required for:** Module 3 (Synthetic Data Generation with Cosmos-Drive-Dreams) - **Optional for notebooks**

### Step-by-Step:
1. **Go to HuggingFace**
   - 🔗 [https://huggingface.co/](https://huggingface.co/)
   ...
4. **Request Dataset Access**
   - 🔗 Go to: [Cosmos-Drive-Dreams Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams)
   - Click "Request Access" button
   - Wait for approval (usually within 24 hours)
   - You'll receive an email when approved

5. **Authenticate (Optional)**
   - Install: `pip install huggingface_hub`
   - Run: `huggingface-cli login`
   - Enter your HuggingFace token (found in Settings → Access Tokens)

### What is HuggingFace?
- Platform for sharing ML models and datasets
- Free to create account
- Required to download Cosmos-Drive-Dreams dataset
- Also useful for accessing pre-trained models
```

---

### 7. `QUICKSTART.md`

#### Before:
```markdown
- Creating NGC account
```

#### After:
```markdown
- Creating HuggingFace account and requesting dataset access
```

---

### 8. `requirements.txt`

#### Before:
```python
# ============================================
# Notes
# ============================================
# Synthetic data generation in Module 3 relies on NVIDIA Omniverse
# (omni.replicator). Install via the Omniverse launcher/Docker image;
# it is not distributed on PyPI, so it is intentionally left out here.
```

#### After:
```python
# ============================================
# Notes
# ============================================
# Synthetic data generation in Module 3 uses NVIDIA Cosmos-Drive-Dreams.
# Download dataset from HuggingFace (requires account and access request).
# Optional: Cosmos-Transfer1 for synthetic generation (see module_3/README.md).
```

---

### 9. `EMERGENCY_CLEANUP.md`

#### Before:
```bash
# Stop all instances with "omniverse" or "vlm" in name
aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=*omniverse*,*vlm*" "Name=instance-state-name,Values=running" \
```

#### After:
```bash
# Stop all instances with "cosmos" or "vlm" in name
aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=*cosmos*,*vlm*" "Name=instance-state-name,Values=running" \
```

---

### 10. `code-examples/README.md`

#### Before:
```markdown
### Module 3: Synthetic Data Generation

**File:** `module_3/generate_synthetic_data.py`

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
```

#### After:
```markdown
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
```

---

## 🔄 Files Renamed

### `code-examples/module_3/generate_synthetic_data.py`
→ **Renamed to:** `code-examples/module_3/generate_synthetic_data_omniverse_legacy.py`
- **Reason**: Kept for reference, but marked as legacy
- **Status**: Still contains Omniverse/Replicator code (intentional)

---

## 📊 Statistics

- **Files Created**: 4 new files
- **Files Modified**: 10 files
- **Files Renamed**: 1 file (to legacy)
- **Total Changes**: ~500+ lines modified/added

---

## 🎯 Key Improvements

1. **Zero Simulator Setup**: Download works immediately without EC2/Docker
2. **AV-Focused**: Specifically designed for autonomous vehicle use cases
3. **Lightweight**: Tutorial-style, not deep dive
4. **Better Integration**: Works seamlessly with Module 4 training pipeline
5. **Real Data**: Uses actual NVIDIA AV dataset instead of generic synthetic generation

---

## ✅ Verification

All Omniverse/Replicator references have been replaced except:
- Legacy file: `generate_synthetic_data_omniverse_legacy.py` (intentionally kept)
- General NGC references (still valid for optional Cosmos-Transfer1 model access)

---

## 📚 References Added

- [Cosmos-Drive-Dreams Toolkit](https://github.com/nv-tlabs/Cosmos-Drive-Dreams)
- [Cosmos-Transfer1 Repository](https://github.com/nvidia-cosmos/cosmos-transfer1)
- [Cosmos-Drive-Dreams Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams)

---

**Generated**: 2025-01-27
**Module**: Module 3 Update
**Status**: ✅ Complete


