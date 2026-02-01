"""
Explore the tinkerbuggy/serve-wine-v1 dataset
"""
from datasets import load_dataset
import torch

print("Downloading tinkerbuggy/serve-wine-v1 dataset...")
print("This may take a while on first download...")
dataset = load_dataset("tinkerbuggy/serve-wine-v1", split="train")

print(f"\nDataset loaded successfully!")
print(f"Total samples: {len(dataset)}")
print(f"Total episodes: {dataset.num_rows}")

# Explore the data structure
sample = dataset[0]
print(f"\nSample data keys: {list(sample.keys())}")

# Check action dimensions
if "action" in sample:
    action = sample["action"]
    if isinstance(action, list):
        action_dim = len(action)
    else:
        action_dim = action.shape[0] if hasattr(action, 'shape') else len(action)
    print(f"\nAction dimension: {action_dim}")
    print(f"Sample action values: {action}")

# Check state/observation dimensions
state_keys = [k for k in sample.keys() if 'state' in k.lower() or 'observation' in k.lower()]
print(f"\nState/observation keys: {state_keys}")
for key in state_keys:
    val = sample[key]
    if hasattr(val, 'shape'):
        print(f"  {key}: shape {val.shape}")
    elif isinstance(val, list):
        print(f"  {key}: list of length {len(val)}")
        if len(val) > 0:
            print(f"    First element type: {type(val[0])}")
            if hasattr(val[0], 'shape'):
                print(f"    First element shape: {val[0].shape}")
    else:
        print(f"  {key}: type {type(val)}")

# Check if images are available
image_keys = [k for k in sample.keys() if 'image' in k.lower()]
print(f"\nAvailable image streams: {image_keys}")
for img_key in image_keys:
    img = sample[img_key]
    if hasattr(img, 'shape'):
        print(f"  {img_key}: shape {img.shape}")
    elif hasattr(img, 'size'):  # PIL Image
        print(f"  {img_key}: PIL Image, size {img.size}")
    else:
        print(f"  {img_key}: type {type(img)}")

# Dataset features
print(f"\nDataset features:")
print(dataset.features)

# Check for episode information
if "episode_index" in sample:
    print(f"\nEpisode info:")
    print(f"  Sample episode_index: {sample['episode_index']}")
    
# Check for timestamps
if "timestamp" in sample:
    print(f"\nTiming info:")
    print(f"  Sample timestamp: {sample['timestamp']}")
