# Fine-Tuning Small Vision Language Models with Synthetic Data

## Overview
This workshop teaches you how to fine-tune and deploy Small Vision Language Models (VLMs) using AWS, NVIDIA Cosmos-Drive-Dreams & Voxel51 services. You'll learn how to download and generate synthetic AV training data, auto-label datasets, fine-tune models, and deploy them for Physical AI use cases.


## Learning Objectives
After completing this workshop, you will be able to:
- Download and generate synthetic AV training data using NVIDIA Cosmos-Drive-Dreams *(Modules only)*
- Auto-label datasets using foundation models and Voxel51 FiftyOne
- Fine-tune VLMs using Amazon SageMaker
- Deploy models to production using SageMaker endpoints
- Monitor and improve model performance over time

## Getting Started

### Choose Your Learning Path

**🚀 Hands-On with Notebooks** 
Run self-contained Jupyter notebooks for practical implementation:
- **[Quick PoC Notebook](notebooks/quick-poc.ipynb)** - 30 minutes, $3-5
- **[Production Pipeline Notebook](notebooks/production-pipeline.ipynb)** - 2 hours, $15-25

**📚 Informational Modules**
Read detailed explanations and theory without running code:
- **[Module 1: Environment Setup](modules/module-1-environment-setup.md)** through **[Module 6: Monitoring](modules/module-6-monitoring-optimization.md)**
- Includes synthetic data generation with NVIDIA Cosmos-Drive-Dreams (not covered in notebooks)

### Prerequisites (For Hands-On Notebooks)

Before running the notebooks, complete these setup steps:

**📋 [See Complete Setup Guide →](BEFORE_YOU_BEGIN.md)**

**Quick Checklist:**
- ✅ AWS Account with admin access
- ✅ AWS CLI configured (`aws configure`)
- ✅ Python 3.9+ installed
- ✅ Basic familiarity with Python and ML concepts

## Architecture Overview
The workshop follows a complete ML pipeline:
1. **Data Generation** → NVIDIA Cosmos-Drive-Dreams provides real-world AV data and synthetic generation
2. **Data Labeling** → Foundation models auto-label via FiftyOne
3. **Model Training** → SageMaker trains VLMs on prepared data
4. **Deployment** → SageMaker endpoints serve the model
5. **Monitoring** → CloudWatch and Model Monitor track performance

## Workshop Modules (Informational Content)

For detailed explanations and step-by-step learning, explore these modules:

| Module | Topic | Duration |
|--------|-------|----------|
| [Module 1](modules/module-1-environment-setup.md) | Environment Setup | 30 min |
| [Module 2](modules/module-2-dataset-preparation.md) | Dataset Preparation & Auto-labeling | 60 min |
| [Module 3](modules/module-3-synthetic-data-generation.md) | **Synthetic Data with Cosmos-Drive-Dreams** | 45 min |
| [Module 4](modules/module-4-model-training.md) | Model Training | 60 min |
| [Module 5](modules/module-5-model-deployment.md) | Model Deployment | 45 min |
| [Module 6](modules/module-6-monitoring-optimization.md) | Monitoring & Optimization | 30 min |

> 💡 **Note:** Module 3 (Synthetic Data Generation with Cosmos-Drive-Dreams) is only covered in the modules, not in the notebooks. The notebooks use pre-generated sample data.

**Code Examples:** All code is available in [`code-examples/`](code-examples/) directory, organized by module.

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
