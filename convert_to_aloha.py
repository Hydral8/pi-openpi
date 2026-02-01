"""
Convert a 6-DOF dataset to ALOHA format (14-DOF) by padding with zeros.

This script:
1. Loads a dataset with 6-dimensional actions/states
2. Pads them to 14 dimensions by adding 8 zeros
3. Saves the converted dataset

Usage:
    python convert_to_aloha.py --input-repo tinkerbuggy/serve-wine-v1 --output-repo your-username/serve-wine-v1-aloha
"""

import argparse
from datasets import load_dataset, Dataset
import numpy as np
from tqdm import tqdm


def pad_to_14d(values, original_dim=6, target_dim=14):
    """Pad a list/array from original_dim to target_dim with zeros.

    Args:
        values: List or array of shape (original_dim,)
        original_dim: Original dimensionality (default: 6)
        target_dim: Target dimensionality (default: 14)

    Returns:
        Padded array of shape (target_dim,)
    """
    if isinstance(values, list):
        values = np.array(values)

    padding = target_dim - original_dim
    if padding < 0:
        raise ValueError(f"Target dim {target_dim} is smaller than original dim {original_dim}")

    # Pad with zeros at the end
    return np.pad(values, (0, padding), mode='constant', constant_values=0).tolist()


def convert_dataset(input_repo, output_repo=None, local_output_dir=None):
    """Convert dataset from 6-DOF to 14-DOF ALOHA format.

    Args:
        input_repo: HuggingFace repo ID of input dataset
        output_repo: Optional HuggingFace repo ID to push to
        local_output_dir: Optional local directory to save to
    """
    print(f"Loading dataset: {input_repo}")
    dataset = load_dataset(input_repo, split="train")

    print(f"Original dataset size: {len(dataset)} samples")

    # Check dimensions
    sample = dataset[0]
    action_dim = len(sample['action'])
    state_dim = len(sample['observation.state'])

    print(f"Original action dim: {action_dim}")
    print(f"Original state dim: {state_dim}")

    if action_dim != 6 or state_dim != 6:
        print(f"Warning: Expected 6D data, got action={action_dim}, state={state_dim}")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return

    # Convert all samples
    print("Converting samples to 14D...")
    converted_samples = []

    for sample in tqdm(dataset):
        converted_sample = {
            'action': pad_to_14d(sample['action'], original_dim=action_dim, target_dim=14),
            'observation.state': pad_to_14d(sample['observation.state'], original_dim=state_dim, target_dim=14),
            'timestamp': sample['timestamp'],
            'frame_index': sample['frame_index'],
            'episode_index': sample['episode_index'],
            'index': sample['index'],
            'task_index': sample['task_index'],
        }

        # Copy any additional fields (like 'task' if present)
        for key in sample.keys():
            if key not in converted_sample:
                converted_sample[key] = sample[key]

        converted_samples.append(converted_sample)

    # Create new dataset
    print("Creating new dataset...")
    converted_dataset = Dataset.from_list(converted_samples)

    # Verify conversion
    sample_converted = converted_dataset[0]
    print(f"\nConverted action dim: {len(sample_converted['action'])}")
    print(f"Converted state dim: {len(sample_converted['observation.state'])}")
    print(f"Sample converted action: {sample_converted['action'][:6]} + {sample_converted['action'][6:]}")

    # Save dataset
    if local_output_dir:
        print(f"\nSaving to local directory: {local_output_dir}")
        converted_dataset.save_to_disk(local_output_dir)
        print("✓ Saved locally!")

    if output_repo:
        print(f"\nPushing to HuggingFace: {output_repo}")
        converted_dataset.push_to_hub(output_repo, private=True)
        print("✓ Pushed to HuggingFace!")
        print(f"\nYou can now use: repo_id='{output_repo}'")

    if not local_output_dir and not output_repo:
        print("\nWarning: No output specified! Use --output-repo or --local-output-dir")
        # Save to default local directory
        default_dir = "./converted_dataset_14d"
        print(f"Saving to default directory: {default_dir}")
        converted_dataset.save_to_disk(default_dir)
        print("✓ Saved locally!")

    print("\n" + "="*60)
    print("Conversion complete!")
    print("="*60)
    print(f"Original: {action_dim}D → Converted: 14D (padded with {14-action_dim} zeros)")
    print(f"Total samples: {len(converted_dataset)}")


def main():
    parser = argparse.ArgumentParser(description="Convert 6-DOF dataset to 14-DOF ALOHA format")
    parser.add_argument(
        "--input-repo",
        type=str,
        required=True,
        help="HuggingFace repo ID of input dataset (e.g., tinkerbuggy/serve-wine-v1)"
    )
    parser.add_argument(
        "--output-repo",
        type=str,
        default=None,
        help="HuggingFace repo ID to push converted dataset to (optional)"
    )
    parser.add_argument(
        "--local-output-dir",
        type=str,
        default=None,
        help="Local directory to save converted dataset (optional)"
    )

    args = parser.parse_args()

    convert_dataset(
        input_repo=args.input_repo,
        output_repo=args.output_repo,
        local_output_dir=args.local_output_dir
    )


if __name__ == "__main__":
    main()
