"""
Generate placeholder sample images for testing the VLM training pipeline.

This script creates simple colored images with text labels to serve as
sample data for testing the training workflow without requiring real images.
"""

import os
import json
from PIL import Image, ImageDraw, ImageFont
import argparse


def create_placeholder_image(text, category, width=640, height=480):
    """
    Create a placeholder image with text and color based on category.
    
    Args:
        text: Text to display on image
        category: Category name (safe, caution, danger)
        width: Image width
        height: Image height
    
    Returns:
        PIL Image object
    """
    # Color scheme based on category
    colors = {
        'safe': ('#4CAF50', '#FFFFFF'),      # Green background, white text
        'caution': ('#FFC107', '#000000'),   # Yellow background, black text
        'danger': ('#F44336', '#FFFFFF')     # Red background, white text
    }
    
    bg_color, text_color = colors.get(category, ('#808080', '#FFFFFF'))
    
    # Create image
    img = Image.new('RGB', (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # Add category label at top
    try:
        # Try to use a nice font
        font_large = ImageFont.truetype("arial.ttf", 48)
        font_small = ImageFont.truetype("arial.ttf", 24)
    except:
        # Fallback to default font
        font_large = ImageFont.load_default()
        font_small = ImageFont.load_default()
    
    # Draw category name
    category_text = f"CATEGORY: {category.upper()}"
    bbox = draw.textbbox((0, 0), category_text, font=font_large)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    position = ((width - text_width) // 2, 50)
    draw.text(position, category_text, fill=text_color, font=font_large)
    
    # Draw description (wrapped)
    max_width = width - 100
    words = text.split()
    lines = []
    current_line = []
    
    for word in words:
        current_line.append(word)
        test_line = ' '.join(current_line)
        bbox = draw.textbbox((0, 0), test_line, font=font_small)
        if bbox[2] - bbox[0] > max_width:
            if len(current_line) > 1:
                current_line.pop()
                lines.append(' '.join(current_line))
                current_line = [word]
            else:
                lines.append(test_line)
                current_line = []
    
    if current_line:
        lines.append(' '.join(current_line))
    
    # Draw wrapped text
    y_position = height // 2 - (len(lines) * 30) // 2
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font_small)
        line_width = bbox[2] - bbox[0]
        x_position = (width - line_width) // 2
        draw.text((x_position, y_position), line, fill=text_color, font=font_small)
        y_position += 35
    
    # Add watermark
    watermark = "Sample Data - Replace with Real Images"
    bbox = draw.textbbox((0, 0), watermark, font=font_small)
    wm_width = bbox[2] - bbox[0]
    draw.text(((width - wm_width) // 2, height - 40), watermark, 
              fill=text_color, font=font_small)
    
    return img


def generate_sample_dataset(output_dir, annotation_file):
    """
    Generate placeholder images based on annotation file.
    
    Args:
        output_dir: Directory to save images
        annotation_file: Path to COCO-format annotation JSON
    """
    # Load annotations
    with open(annotation_file, 'r') as f:
        data = json.load(f)
    
    # Create category lookup
    categories = {cat['id']: cat['name'] for cat in data['categories']}
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate images
    print(f"Generating images in {output_dir}...")
    for img_info in data['images']:
        img_id = img_info['id']
        filename = img_info['file_name']
        
        # Find annotation for this image
        annotation = next((ann for ann in data['annotations'] 
                          if ann['image_id'] == img_id), None)
        
        if annotation:
            category_id = annotation['category_id']
            category_name = categories[category_id]
            caption = annotation['caption']
            
            # Create image
            img = create_placeholder_image(caption, category_name)
            
            # Save image
            output_path = os.path.join(output_dir, filename)
            img.save(output_path)
            print(f"  ✓ Created {filename} ({category_name})")
        else:
            print(f"  ✗ No annotation found for {filename}")
    
    print(f"\n✓ Generated {len(data['images'])} images")


def main():
    parser = argparse.ArgumentParser(
        description='Generate placeholder sample images for VLM training'
    )
    parser.add_argument(
        '--output-dir',
        default='sample-data/images',
        help='Output directory for images'
    )
    parser.add_argument(
        '--annotations-dir',
        default='sample-data/annotations',
        help='Directory containing annotation JSON files'
    )
    
    args = parser.parse_args()
    
    # Generate images for each split
    splits = ['train', 'val', 'test']
    
    for split in splits:
        annotation_file = os.path.join(args.annotations_dir, f'{split}.json')
        output_dir = os.path.join(args.output_dir, split)
        
        if os.path.exists(annotation_file):
            print(f"\n{'='*60}")
            print(f"Generating {split.upper()} images")
            print('='*60)
            generate_sample_dataset(output_dir, annotation_file)
        else:
            print(f"Warning: {annotation_file} not found, skipping {split}")
    
    print(f"\n{'='*60}")
    print("✓ Sample dataset generation complete!")
    print('='*60)
    print("\nNext steps:")
    print("1. Review the generated images in sample-data/images/")
    print("2. Replace with real images for actual training")
    print("3. Run: python code-examples/module-4/train.py --data_dir sample-data/")


if __name__ == '__main__':
    main()
