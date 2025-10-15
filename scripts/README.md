# Workshop Scripts

Utility scripts for the VLM workshop.

---

## 📊 Cost Calculator

**`cost_calculator.py`** - Interactive TCO calculator for production planning

### Quick Start

```bash
# Calculate cost for 10K images
python scripts/cost_calculator.py --images 10000

# Compare all scenarios
python scripts/cost_calculator.py --compare

# Calculate ROI vs manual labeling
python scripts/cost_calculator.py --images 10000 --roi
```

### Usage Examples

#### Basic Cost Calculation
```bash
python scripts/cost_calculator.py --images 10000
```

**Output:**
```
======================================================================
💰 COST BREAKDOWN: 10,000 Images
======================================================================

📊 One-Time Costs:
   Auto-labeling (Nova Pro):        $      7.50

📊 Monthly Recurring Costs:
   Training (retraining):            $      0.56
   Deployment (endpoints):           $  1,080.00
   Storage (S3):                     $      5.12
   Monitoring (CloudWatch):          $    189.00

----------------------------------------------------------------------
   First Month Total:                $  1,282.18
   Ongoing Monthly:                  $  1,274.68
======================================================================
```

#### With Weekly Retraining
```bash
python scripts/cost_calculator.py --images 50000 --frequency weekly
```

#### With HyperPod (100+ GPUs)
```bash
python scripts/cost_calculator.py --images 100000 --hyperpod
```

#### Compare Scenarios
```bash
python scripts/cost_calculator.py --compare
```

**Output:**
```
======================================================================
📊 SCENARIO COMPARISON
======================================================================

Scenario                       First Month     Monthly Ongoing
----------------------------------------------------------------------
PoC (100 images)               $      198.04  $      197.96
Pilot (1K images)              $    1,283.25  $    1,282.50
Production (10K images)        $    2,566.68  $    2,559.18
Scale (100K images)            $    7,944.75  $    7,869.75
Enterprise (100K + HyperPod)   $   11,019.75  $   10,944.75

======================================================================
```

#### ROI Analysis
```bash
python scripts/cost_calculator.py --images 10000 --roi
```

**Output:**
```
======================================================================
💡 ROI ANALYSIS: 10,000 Images
======================================================================

📊 Labeling Cost Comparison:
   Manual labeling:                  $  5,000.00
   Auto-labeling (Nova Pro):         $      7.50
   Savings:                          $  4,992.50

📊 Total Cost Analysis:
   First month (with setup):         $  1,282.18
   Payback period:                   0.3 months
   ROI (labeling savings):                389.3%

======================================================================
```

### Command-Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--images N` | Number of images to process | Required |
| `--frequency` | Training frequency (daily/weekly/monthly/quarterly) | monthly |
| `--instances N` | Number of deployment instances | 2 |
| `--hours N` | Deployment hours per day | 24 |
| `--hyperpod` | Use HyperPod for training | False |
| `--compare` | Compare different scenarios | - |
| `--roi` | Calculate ROI vs manual labeling | - |

### Cost Assumptions

#### Pricing (us-east-1, 2025):
- **Nova Pro:** $0.003 per 1K tokens (~250 tokens/image)
- **ml.g4dn.xlarge:** $0.75/hour (training/inference)
- **ml.p4d.24xlarge:** $32.77/hour (HyperPod)
- **ml.m5.xlarge:** $0.23/hour (processing/monitoring)
- **S3 Standard:** $0.023/GB/month
- **Spot instances:** 70% discount applied to training

#### Estimates:
- Image size: 500KB average
- Training time: 15 min per 1K images (single GPU)
- Manual labeling: $0.50 per image
- Model artifacts: 1GB per version (keep 3)

### Use Cases

#### 1. Budget Planning
```bash
# Get cost estimate for your dataset
python scripts/cost_calculator.py --images YOUR_IMAGE_COUNT
```

#### 2. Frequency Analysis
```bash
# Compare monthly vs weekly retraining
python scripts/cost_calculator.py --images 50000 --frequency monthly
python scripts/cost_calculator.py --images 50000 --frequency weekly
```

#### 3. Scaling Decision
```bash
# When to use HyperPod?
python scripts/cost_calculator.py --images 100000
python scripts/cost_calculator.py --images 100000 --hyperpod
```

#### 4. ROI Justification
```bash
# Show savings vs manual labeling
python scripts/cost_calculator.py --images 10000 --roi
```

---

## 🔧 Other Scripts

### `generate_sample_images.py`
Generate sample dataset for testing (if exists in your workshop).

### `validate_environment.py`
Located in `code-examples/module-1/setup_validation.py` - validates your AWS environment.

---

## 💡 Tips

### Cost Optimization:
1. **Use spot instances** - Already included (70% savings)
2. **Right-size deployment** - Use `--hours` for part-time deployment
3. **Optimize retraining** - Use `--frequency quarterly` if data is stable
4. **Scale gradually** - Start with 2 instances, let auto-scaling handle peaks

### When to Use HyperPod:
- Dataset > 50K images
- Training time > 4 hours on single GPU
- Need faster iteration cycles
- Production scale requirements

### Cost Comparison:
```bash
# Small scale (< 10K images)
python scripts/cost_calculator.py --images 5000
# Recommendation: Single GPU, monthly retraining

# Medium scale (10K-50K images)
python scripts/cost_calculator.py --images 25000 --frequency weekly
# Recommendation: Single GPU with spot, weekly retraining

# Large scale (> 50K images)
python scripts/cost_calculator.py --images 100000 --hyperpod --frequency weekly
# Recommendation: HyperPod, weekly retraining
```

---

## 📚 Related Documentation

- **[Production Pipeline Guide](../docs/PRODUCTION_PIPELINE.md)** - Implementation details
- **[Quick PoC Notebook](../notebooks/quick-poc.ipynb)** - 30-minute validation
- **[Cost Management](../README.md#cost-management)** - General cost tips
- **[Emergency Cleanup](../EMERGENCY_CLEANUP.md)** - Stop all resources

---

## 🤝 Contributing

To update pricing or add new scenarios:
1. Edit `cost_calculator.py`
2. Update `INSTANCE_COSTS` dictionary
3. Test with `--compare` flag
4. Update this README with examples
