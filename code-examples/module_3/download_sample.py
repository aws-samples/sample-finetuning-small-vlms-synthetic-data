from fiftyone.utils.huggingface import load_from_hub

# Load the dataset
# Note: other available arguments include 'max_samples', etc
dataset = load_from_hub("dgural/Cosmos-Dreams-Sample")
dataset.name = "Cosmos-Synthetic-Base"
dataset.persistent = True
