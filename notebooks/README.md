# Workshop Notebooks

## 📓 Available Notebooks

### For Decision-Makers & Evaluators:
**→ `quick-poc.ipynb`** (NEW)
- ⏱️ **30 minutes** to complete
- 💰 **$3-5** estimated cost
- 🎯 **Goal:** Validate the AWS + Voxel51 + NVIDIA stack
- **Use when:** Evaluating if this stack meets your production needs
- **Outputs:** Performance metrics, cost projections, decision matrix

### For Production (Self-Contained):
**→ `production-pipeline.ipynb`** (NEW)
- ⏱️ **~2 hours** to complete
- 💰 **$15-25** estimated cost
- 🎯 **Goal:** Build a production-ready MLOps pipeline end-to-end
- **Use when:** Moving from PoC to production or running full training+deploy
- **Outputs:** Trained model, registered model, deployed endpoint, monitoring, automated retraining pipeline

### For Production Implementation:
**→ [Production Pipeline Guide](../docs/PRODUCTION_PIPELINE.md)**
- ⏱️ **2-4 hours** to implement
- 💰 **$50-100** for full setup
- 🎯 **Goal:** Production-ready MLOps pipeline
- **Use when:** Moving from PoC to production
- **Includes:** Experiments, registry, blue/green, monitoring, auto-scaling

---

## Which Notebook Should I Use?

### Scenario 1: "I need to decide if this stack is right for us"
✅ Use **`quick-poc.ipynb`**
- Proves the stack works in 30 minutes
- Shows cost projections at scale
- Provides decision metrics

### Scenario 2: "I want to learn VLM fine-tuning end-to-end"
✅ **Choose one:**
- **For hands-on learning:** Run **`production-pipeline.ipynb`** (self-contained, 2 hours)
- **For deep theory:** Follow modules 1-6 step-by-step (educational, 4-5 hours)
- **For both:** Do modules first, then run notebook to reinforce learning

### Scenario 3: "I already have labeled data, just need to train"
✅ Use **`production-pipeline.ipynb`**
- Skip earlier modules if desired
- Includes training, registry, deployment, monitoring

---

## Quick Start

### For Quick PoC:
```bash
# Prerequisites: AWS account + Bedrock access (see BEFORE_YOU_BEGIN.md Section 5)
# 1. Open SageMaker Studio
# 2. Upload quick-poc.ipynb
# 3. Add this as FIRST cell and run it:
```

```python
# Cell 1: Initialize notebook environment
from notebook_setup import initialize_notebook, get_sample_image_path

# This will:
# - Configure all paths correctly
# - Auto-generate sample data if missing
# - Verify all dependencies
config = initialize_notebook()
```

```bash
# 4. Run all remaining cells
# 5. Review decision metrics at the end
```

### For Full Workshop or Production:
```bash
# 1. Complete BEFORE_YOU_BEGIN.md
# 2. Follow modules 1-3 (optional for production)
# 3. Run notebooks/production-pipeline.ipynb (self-contained)
# 4. Add the initialization cell (see above) as first cell
# 5. Review docs/PRODUCTION_PIPELINE.md for deeper guidance
```

### Important: Notebook Setup

Both notebooks ship with a first cell titled **"CELL 1: WORKSHOP INITIALIZATION"**. Running this cell:
- ✅ Installs dependencies from `requirements.txt`
- ✅ Configures import paths (including `code-examples/`)
- ✅ Generates sample data if missing
- ✅ Returns a configuration object (`config`) with common paths

Simply run the first cell before executing any subsequent cells—no manual edits are required.

---

## Notebook Comparison

| Feature | quick-poc.ipynb | production-pipeline.ipynb |
|---------|-----------------|---------------------------|
| **Time** | 30 min | ~2 hours |
| **Cost** | $3-5 | $15-25 |
| **Prerequisites** | AWS account + Bedrock access | AWS account + SageMaker access |
| **Data** | Uses sample data | Your data or sample data |
| **Outputs** | Decision metrics | Trained model, registry, endpoint, monitoring, retraining pipeline |
| **Target Audience** | Decision-makers | Production engineers & practitioners |
| **Depth** | High-level validation | End-to-end production |

---

## Support

- 📚 [Troubleshooting Guide](../docs/TROUBLESHOOTING.md)
- 📖 [FAQ](../docs/FAQ.md)
- 💡 [Main README](../README.md)
