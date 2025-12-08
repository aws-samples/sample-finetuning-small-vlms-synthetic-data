"""
Notebook Setup Utilities
Provides path configuration and sample data generation for workshop notebooks.
"""

import os
import sys
import subprocess
from pathlib import Path
from types import SimpleNamespace


def setup_paths():
    """
    Configure all paths for notebook execution.
    Handles execution from both notebooks/ directory and project root.
    
    Returns:
        dict: Dictionary containing configured paths
    """
    # Determine notebook location
    notebook_dir = Path().absolute()
    
    # Determine project root (parent of notebooks/)
    if notebook_dir.name == 'notebooks':
        project_root = notebook_dir.parent
    else:
        # Running from project root or elsewhere
        project_root = notebook_dir
        
    print(f"📍 Notebook directory: {notebook_dir}")
    print(f"📁 Project root: {project_root}")
    
    # Add code-examples to Python path
    code_examples_path = project_root / 'code-examples'
    if code_examples_path.exists():
        if str(code_examples_path) not in sys.path:
            sys.path.insert(0, str(code_examples_path))
        print(f"✅ Code examples path added: {code_examples_path}")
    else:
        print(f"⚠️  Warning: code-examples not found at {code_examples_path}")
    
    # Verify critical paths exist
    critical_paths = {
        'Sample Data': project_root / 'sample-data',
        'Annotations': project_root / 'sample-data' / 'annotations',
        'Scripts': project_root / 'scripts',
        'Module 2 Code': code_examples_path / 'module_2',
        'Module 4 Code': code_examples_path / 'module_4',
        'Module 5 Code': code_examples_path / 'module_5',
    }
    
    print("\n🔍 Verifying paths:")
    all_exist = True
    for name, path in critical_paths.items():
        exists = path.exists()
        status = "✅" if exists else "❌"
        print(f"   {status} {name}: {path.relative_to(project_root)}")
        if not exists and name not in ['Sample Data']:  # Sample data will be generated
            all_exist = False
    
    if not all_exist:
        print("\n⚠️  Some paths are missing. Ensure you're running from the correct directory.")
        print("   Expected structure:")
        print("   project-root/")
        print("   ├── notebooks/          (run notebooks from here)")
        print("   ├── code-examples/")
        print("   ├── sample-data/")
        print("   └── scripts/")
    else:
        print("\n✅ All critical paths verified!")
    
    # Set working directory for consistency
    os.chdir(project_root)
    print(f"\n📂 Working directory set to: {os.getcwd()}")
    
    sample_data_dir = project_root / 'sample-data'
    scripts_dir = project_root / 'scripts'

    return {
        'notebook_dir': notebook_dir,
        'project_root': project_root,
        'code_examples_dir': code_examples_path,
        'code_examples': code_examples_path,
        'sample_data_dir': sample_data_dir,
        'sample_data': sample_data_dir,
        'scripts_dir': scripts_dir,
        'scripts': scripts_dir,
    }


def ensure_sample_data(project_root=None):
    """
    Check for sample data and generate if missing.
    
    Args:
        project_root: Path to project root (auto-detected if None)
        
    Returns:
        dict: Statistics about sample data
    """
    if project_root is None:
        project_root = Path().absolute()
        if project_root.name == 'notebooks':
            project_root = project_root.parent
    else:
        project_root = Path(project_root)
    
    print("🔍 Checking for sample data...")
    
    sample_data_path = project_root / 'sample-data' / 'images'
    has_images = sample_data_path.exists() and any(sample_data_path.rglob('*.jpg'))
    
    if not has_images:
        print("⚠️  Sample data not found. Generating sample images...")
        print("   This will create synthetic images for demo purposes.")
        
        # Generate sample data
        script_path = project_root / 'scripts' / 'generate_sample_images.py'
        
        if not script_path.exists():
            raise FileNotFoundError(f"Sample data generator not found: {script_path}")
        
        # Validate script path is within project root to prevent path traversal
        try:
            script_path_resolved = script_path.resolve()
            project_root_resolved = project_root.resolve()
            if not str(script_path_resolved).startswith(str(project_root_resolved)):
                raise ValueError("Script path is outside project root")
        except (ValueError, OSError) as e:
            raise ValueError(f"Invalid script path: {e}")
        
        try:
            # Safe: Path validated above to be within project root
            # nosec B603 - script path is validated and controlled
            result = subprocess.run(
                [sys.executable, str(script_path_resolved)],
                capture_output=True,
                text=True,
                cwd=str(project_root_resolved),
                check=False
            )
            
            if result.returncode == 0:
                print("\n✅ Sample data generated successfully!")
                print(f"   Location: {sample_data_path}")
            else:
                print(f"\n❌ Error generating sample data:")
                print(result.stderr)
                raise RuntimeError("Failed to generate sample data")
        except Exception as e:
            print(f"\n❌ Error running generator script: {e}")
            raise
    else:
        print("✅ Sample data found")
    
    # Count images
    stats = {}
    for split in ['train', 'val', 'test']:
        split_path = sample_data_path / split
        if split_path.exists():
            images = list(split_path.glob('*.jpg'))
            stats[split] = len(images)
            print(f"   {split.capitalize()}: {len(images)} images")
        else:
            stats[split] = 0
            print(f"   {split.capitalize()}: 0 images (directory not found)")
    
    print("\n💡 To use your own data: Replace files in sample-data/images/ before running")
    
    return stats


def get_sample_image_path(split='train', index=0, project_root=None):
    """
    Get path to a sample image, handling different naming conventions.
    
    Args:
        split: Dataset split ('train', 'val', or 'test')
        index: Image index (0-based)
        project_root: Path to project root (auto-detected if None)
        
    Returns:
        Path: Path to the sample image
        
    Raises:
        FileNotFoundError: If no images found in the specified split
    """
    if project_root is None:
        project_root = Path().absolute()
        if project_root.name == 'notebooks':
            project_root = project_root.parent
    else:
        project_root = Path(project_root)
    
    split_dir = project_root / 'sample-data' / 'images' / split
    
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    
    # Get all images in the split
    images = sorted(split_dir.glob('*.jpg'))
    
    if not images:
        raise FileNotFoundError(f"No images found in {split_dir}")
    
    if index >= len(images):
        raise IndexError(f"Index {index} out of range. Only {len(images)} images available.")
    
    return images[index]

def install_dependencies(project_root):
    """
    Install packages from requirements.txt in the project root.
    """
    requirements_file = project_root / 'requirements.txt'
    if not requirements_file.exists():
        print(f"⚠️  Warning: requirements.txt not found at {requirements_file}")
        return

    # Validate requirements file path is within project root to prevent path traversal
    try:
        requirements_file_resolved = requirements_file.resolve()
        project_root_resolved = project_root.resolve()
        if not str(requirements_file_resolved).startswith(str(project_root_resolved)):
            raise ValueError("Requirements file is outside project root")
    except (ValueError, OSError) as e:
        raise ValueError(f"Invalid requirements file path: {e}")

    print(f"\n📦 Installing dependencies from {requirements_file_resolved}...")
    try:
        # Upgrade pip first - using only static strings and sys.executable
        # nosec B603 - using only static strings with sys.executable
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'],
            capture_output=True,
            text=True,
            check=True
        )
        # Install requirements - path validated above to be within project root
        # nosec B603 - requirements file path validated above
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-r', str(requirements_file_resolved)],
            capture_output=True,
            text=True,
            check=True
        )
        print("   ✓ Dependencies installed successfully.")
    except subprocess.CalledProcessError as e:
        print("\n❌ Error installing dependencies:")
        print(e.stderr)
        raise
    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")
        raise

def initialize_notebook():
    """
    Complete initialization for workshop notebooks.
    Combines path setup, dependency installation, and sample data generation.
    
    Returns:
        dict: Configuration dictionary with paths and stats
    """
    print("="*70)
    print("NOTEBOOK INITIALIZATION")
    print("="*70)
    print()
    
    # Setup paths
    paths = setup_paths()
    
    # Install dependencies
    install_dependencies(paths['project_root'])
    
    print()
    print("="*70)
    
    # Ensure sample data exists
    stats = ensure_sample_data(paths['project_root'])
    
    print("="*70)
    print("✅ INITIALIZATION COMPLETE")
    print("="*70)
    
    config_dict = {
        **paths,
        'sample_data_stats': stats,
        'requirements_file': paths['project_root'] / 'requirements.txt'
    }

    return SimpleNamespace(**config_dict)

if __name__ == "__main__":
    # Test the setup
    config = initialize_notebook()
    print("\nConfiguration:")
    for key, value in config.__dict__.items():
        if key != 'sample_data_stats':
            print(f"  {key}: {value}")
    print(f"  sample_data_stats: {config.sample_data_stats}")
