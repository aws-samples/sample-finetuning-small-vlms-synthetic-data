# Sample Dataset

This directory contains a small sample dataset for testing the VLM fine-tuning workflow locally before deploying to AWS.

## Dataset Structure

```
sample-data/
├── README.md
├── images/
│   ├── train/
│   │   ├── image_001.jpg
│   │   ├── image_002.jpg
│   │   └── ...
│   ├── val/
│   │   ├── image_011.jpg
│   │   └── ...
│   └── test/
│       ├── image_016.jpg
│       └── ...
├── annotations/
│   ├── train.json
│   ├── val.json
│   └── test.json
└── labels.txt
```

## Dataset Format

The dataset uses COCO-style JSON format for annotations:

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "image_001.jpg",
      "width": 640,
      "height": 480
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 0,
      "caption": "A safe warehouse environment with proper lighting"
    }
  ],
  "categories": [
    {"id": 0, "name": "safe"},
    {"id": 1, "name": "caution"},
    {"id": 2, "name": "danger"}
  ]
}
```

## Quick Start

### Option 1: Use Provided Sample Data
The sample images are placeholder examples. For real training, replace with your own images.

### Option 2: Generate Your Own Sample Data
```bash
python scripts/generate_sample_data.py --output sample-data/ --num_samples 20
```

### Option 3: Download Public Dataset
```bash
# Download from AWS Open Data or other sources
python scripts/download_dataset.py --dataset coco_sample --output sample-data/
```

## Using This Dataset

### Local Testing
```python
from code_examples.module_4.train import VLMDataset

dataset = VLMDataset(
    data_dir="sample-data/images/train",
    annotation_file="sample-data/annotations/train.json"
)
```

### Upload to S3 for SageMaker
```bash
aws s3 sync sample-data/ s3://your-bucket/sample-data/
```

## Dataset Statistics

- **Total Images:** 20
- **Train:** 14 images (70%)
- **Validation:** 3 images (15%)
- **Test:** 3 images (15%)
- **Categories:** 3 (safe, caution, danger)
- **Image Size:** 640x480 (resized during training)

## License

Sample images are for educational purposes only. Replace with your own data for production use.
