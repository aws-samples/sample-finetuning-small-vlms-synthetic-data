"""
Module 3: Synthetic Data Generation - Omniverse Script
"""

import omni.replicator as rep

def setup_scene():
    """Configure the Omniverse scene with camera and lighting."""
    
    with rep.new_layer():
        # Set up camera
        camera = rep.create.camera(position=(0, 5, 10))
        
        # Add dome lighting
        rep.create.light(
            light_type="dome",
            intensity=1000,
            rotation=(0, 0, 45)
        )
        
        return camera

def load_assets(asset_path):
    """Load 3D assets into the scene."""
    
    asset = rep.create.from_usd(
        usd_path=asset_path,
        position=(0, 0, 0)
    )
    
    return asset

def configure_randomization(asset):
    """Configure randomization for lighting and object poses."""
    
    with rep.trigger.on_frame():
        # Randomize lighting
        rep.modify.light(
            light_type="dome",
            intensity=rep.distribution.uniform(500, 1500)
        )
        
        # Randomize object position
        rep.modify.pose(
            asset,
            position=rep.distribution.uniform((-2, 0, -2), (2, 0, 2))
        )

def setup_writer(output_dir):
    """Configure the output writer for synthetic data."""
    
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(
        output_dir=output_dir,
        rgb=True,
        bounding_box_2d=True
    )
    
    return writer

def generate_dataset(asset_path, output_dir, num_frames=1000):
    """
    Generate synthetic dataset.
    
    Args:
        asset_path: Path to 3D asset USD file
        output_dir: S3 or local path for output
        num_frames: Number of synthetic images to generate
    """
    
    print(f"Generating {num_frames} synthetic images...")
    
    # Setup scene
    camera = setup_scene()
    asset = load_assets(asset_path)
    
    # Configure randomization
    configure_randomization(asset)
    
    # Setup writer
    writer = setup_writer(output_dir)
    
    # Generate dataset
    rep.orchestrator.run()
    
    print(f"✓ Generated synthetic dataset at {output_dir}")

if __name__ == "__main__":
    # Example usage
    ASSET_PATH = "s3://your-bucket/assets/model.usd"
    OUTPUT_DIR = "s3://vlm-workshop-{ACCOUNT_ID}/synthetic_data"
    
    generate_dataset(ASSET_PATH, OUTPUT_DIR, num_frames=1000)
