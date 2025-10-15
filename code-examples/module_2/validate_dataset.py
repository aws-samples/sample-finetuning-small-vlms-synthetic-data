import json
import os
from pathlib import Path
import shutil
import sys

def validate_dataset(input_dir, output_dir):
    """Validate dataset quality and structure"""
    
    print(f"Validating dataset in: {input_dir}")
    
    # Check for annotations
    annotations_file = Path(input_dir) / 'annotations' / 'train.json'
    
    if not annotations_file.exists():
        print("⚠️  No annotations found, copying data as-is")
        shutil.copytree(input_dir, output_dir, dirs_exist_ok=True)
        return {'validation_passed': True, 'num_images': 0}
    
    # Load and validate annotations
    with open(annotations_file) as f:
        data = json.load(f)
    
    num_images = len(data.get('images', []))
    num_annotations = len(data.get('annotations', []))
    
    print(f"\nDataset Statistics:")
    print(f"  Images: {num_images}")
    print(f"  Annotations: {num_annotations}")
    
    # Check for missing labels
    image_ids = {img['id'] for img in data.get('images', [])}
    annotated_ids = {ann['image_id'] for ann in data.get('annotations', [])}
    missing = image_ids - annotated_ids
    
    if missing:
        print(f"  ⚠️  {len(missing)} images without annotations")
    else:
        print(f"  ✓ All images have annotations")
    
    # Check label distribution
    label_counts = {}
    for ann in data.get('annotations', []):
        label = ann.get('category_id', 'unknown')
        label_counts[label] = label_counts.get(label, 0) + 1
    
    print(f"  Label distribution: {label_counts}")
    
    # Copy validated data
    shutil.copytree(input_dir, output_dir, dirs_exist_ok=True)
    
    # Write validation report
    report = {
        'num_images': num_images,
        'num_annotations': num_annotations,
        'missing_labels': len(missing),
        'label_distribution': label_counts,
        'validation_passed': len(missing) == 0
    }
    
    with open(Path(output_dir) / 'validation_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n✓ Validation complete")
    return report

if __name__ == '__main__':
    input_dir = '/opt/ml/processing/input'
    output_dir = '/opt/ml/processing/output'
    
    report = validate_dataset(input_dir, output_dir)
    
    if not report['validation_passed']:
        print("⚠️  Validation warnings present, but continuing...")
