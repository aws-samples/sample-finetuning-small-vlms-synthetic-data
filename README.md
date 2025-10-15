# Fine-Tuning Small Vision Language Models with Synthetic Data

## Overview
This workshop teaches you how to fine-tune and deploy Small Vision Language Models (VLMs) using AWS, NVIDIA Omniverse & Voxel51 services. You'll learn how to generate synthetic training data, auto-label datasets, fine-tune models, and deploy them for Physical AI use cases.

**Time to complete:** 30 minutes to 5 hours (depending on path)  
**Cost to complete:** $3-75 (varies by path and instance types used)
- Quick PoC: $3-5 (30 min)
- Production Pipeline: $15-25 (2 hours)
- Full Educational Modules: $25-75 (4-5 hours)

## Prerequisites
- AWS Account with admin access
- Familiarity with Python
- Basic understanding of machine learning concepts

## Learning Objectives
After completing this workshop, you will be able to:
- Generate synthetic training data using NVIDIA Omniverse
- Auto-label datasets using foundation models and Voxel51 FiftyOne
- Fine-tune VLMs using Amazon SageMaker
- Deploy models to production using SageMaker endpoints
- Monitor and improve model performance over time

## Architecture Overview
The workshop follows a complete ML pipeline:
1. **Data Generation** → NVIDIA Omniverse creates synthetic datasets
2. **Data Labeling** → Foundation models auto-label via FiftyOne
3. **Model Training** → SageMaker trains VLMs on prepared data
4. **Deployment** → SageMaker endpoints serve the model
5. **Monitoring** → CloudWatch and Model Monitor track performance

## Workshop Modules

### [Module 1: Environment Setup](modules/module-1-environment-setup.md) (30 minutes)
- Configure AWS permissions
- Launch SageMaker Studio
- Set up development environment

### [Module 2: Dataset Preparation](modules/module-2-dataset-preparation.md) (60 minutes)
- Auto-label VQA with foundation models
- Curate datasets with FiftyOne
- Prepare training manifests

### [Module 3: Synthetic Data Generation](modules/module-3-synthetic-data-generation.md) (45 minutes)
- Install NVIDIA Omniverse
- Create synthetic datasets
- Export labeled data to FiftyOne

### [Module 4: Model Training](modules/module-4-model-training.md) (60 minutes)
- Select model architecture
- Configure training jobs
- Fine-tune on SageMaker

### [Module 5: Model Deployment](modules/module-5-model-deployment.md) (45 minutes)
- Create SageMaker endpoints
- Configure auto-scaling
- Test inference

### [Module 6: Monitoring & Optimization](modules/module-6-monitoring-optimization.md) (30 minutes)
- Set up Model Monitor
- Configure alerts
- Implement improvement pipeline

## Code Examples
All code examples are available in the [`code-examples/`](code-examples/) directory, organized by module.

## Getting Started

### 🎯 Choose Your Path:

This workshop offers **TWO distinct paths** - choose based on your goals:

#### **Path A: Notebooks (Fastest - Recommended for Most Users)**
Self-contained Jupyter notebooks you can run start-to-finish:

**For Decision-Makers (30 minutes):**
- **[Quick PoC Notebook](notebooks/quick-poc.ipynb)** - Validate the stack, get cost projections, make a decision
- **Cost:** $3-5 | **Output:** Decision metrics

**For Production Engineers (2 hours):**
- **[Production Pipeline Notebook](notebooks/production-pipeline.ipynb)** - Complete MLOps pipeline
- **Cost:** $15-25 | **Output:** Trained model, deployed endpoint, monitoring, automated retraining

#### **Path B: Modules (Educational - Step-by-Step Learning)**
Detailed modules for deep understanding of each component:

1. **[Before You Begin](BEFORE_YOU_BEGIN.md)** ⭐ Start here! (30-45 min)
2. **[Quick Start Guide](QUICKSTART.md)** - Get running in 10 minutes
3. **[Module 1: Environment Setup](modules/module-1-environment-setup.md)** - Begin the workshop
4. Follow modules 1-6 in sequence (complete all 6 modules)

**When to use Path B:** You want to learn each component in depth, understand the theory, and build from scratch.

### 📚 Helpful Resources:
- **[Console Quick Links](CONSOLE_LINKS.md)** - Bookmark this! All AWS console links
- **[Emergency Cleanup](EMERGENCY_CLEANUP.md)** - Stop all resources immediately
- **[Troubleshooting Guide](docs/TROUBLESHOOTING.md)** - Common issues and solutions
- **[Notebooks README](notebooks/README.md)** - Detailed notebook comparison

## Cost Management

### 💰 Cost Calculator
Estimate costs before you start:
```bash
python scripts/cost_calculator.py --images 10000
python scripts/cost_calculator.py --compare  # Compare scenarios
python scripts/cost_calculator.py --roi      # Calculate ROI
```

### Cost Optimization Tips:
- Use spot instances where possible (70% savings)
- Stop SageMaker Studio when not in use
- Delete endpoints after testing
- Review the cleanup section in each module
- See [Cost Calculator README](scripts/README.md) for detailed analysis

## Support
For questions or issues:
- 📚 [Troubleshooting Guide](docs/TROUBLESHOOTING.md) - Common issues and solutions
- 📖 [FAQ](docs/FAQ.md) - Frequently asked questions
- 💡 [Glossary](docs/GLOSSARY.md) - Terms and definitions
- 🔧 [Code Examples README](code-examples/README.md) - How to use the code
- Review the troubleshooting section in each module
- Check AWS documentation for service-specific issues

## License
MIT License - See [LICENSE](LICENSE) for details
