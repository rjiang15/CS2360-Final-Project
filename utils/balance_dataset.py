#!/usr/bin/env python3
"""
Create a balanced dataset by undersampling the majority class.

This script filters out abstained samples and creates a balanced dataset
with equal numbers of hallucinated and non-hallucinated samples.

Usage:
    python -m utils.balance_dataset \
        --input_dir output/newgen1000/Llama-3.1-8B-Instruct/training_data_top20 \
        --output_dir output/newgen1000/Llama-3.1-8B-Instruct/training_data_balanced

    # With custom random seed
    python -m utils.balance_dataset \
        --input_dir output/newgen1000/Llama-3.1-8B-Instruct/training_data_top20 \
        --output_dir output/newgen1000/Llama-3.1-8B-Instruct/training_data_balanced \
        --seed 42
"""

import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd


def create_balanced_dataset(
    input_dir: Path,
    output_dir: Path,
    seed: int = 42
) -> pd.DataFrame:
    """
    Create a balanced dataset by undersampling the majority class.

    Only includes samples where abstained=False.

    Args:
        input_dir: Directory containing metadata.csv and logprobs_top20/
        output_dir: Directory to save balanced dataset
        seed: Random seed for reproducibility

    Returns:
        DataFrame with balanced metadata
    """
    np.random.seed(seed)

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    # Load metadata
    metadata_path = input_dir / 'metadata.csv'
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    df = pd.read_csv(metadata_path)
    print(f"Loaded {len(df)} total samples")

    # Filter out abstained samples
    df_non_abstained = df[df['abstained'] == False].copy()
    print(f"After filtering abstained=False: {len(df_non_abstained)} samples")

    # Split by hallucination status
    df_hallucinated = df_non_abstained[df_non_abstained['hallucinated'] == True]
    df_not_hallucinated = df_non_abstained[df_non_abstained['hallucinated'] == False]

    n_hallucinated = len(df_hallucinated)
    n_not_hallucinated = len(df_not_hallucinated)

    print(f"\nClass distribution (non-abstained only):")
    print(f"  Hallucinated:     {n_hallucinated}")
    print(f"  Not hallucinated: {n_not_hallucinated}")

    # Determine minority class size
    minority_size = min(n_hallucinated, n_not_hallucinated)

    if minority_size == 0:
        raise ValueError("One of the classes has 0 samples. Cannot create balanced dataset.")

    print(f"\nMinority class size: {minority_size}")
    print(f"Creating balanced dataset with {minority_size * 2} total samples")

    # Undersample majority class
    if n_hallucinated > n_not_hallucinated:
        # Hallucinated is majority - undersample it
        df_hallucinated_sampled = df_hallucinated.sample(n=minority_size, random_state=seed)
        df_not_hallucinated_sampled = df_not_hallucinated
        majority_class = "hallucinated"
    elif n_not_hallucinated > n_hallucinated:
        # Not hallucinated is majority - undersample it
        df_hallucinated_sampled = df_hallucinated
        df_not_hallucinated_sampled = df_not_hallucinated.sample(n=minority_size, random_state=seed)
        majority_class = "not_hallucinated"
    else:
        # Already balanced
        df_hallucinated_sampled = df_hallucinated
        df_not_hallucinated_sampled = df_not_hallucinated
        majority_class = "none (already balanced)"

    print(f"Undersampled class: {majority_class}")

    # Combine balanced dataset
    df_balanced = pd.concat([df_hallucinated_sampled, df_not_hallucinated_sampled])
    df_balanced = df_balanced.sort_values('index').reset_index(drop=True)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine logprobs subdirectory name
    logprobs_subdir = None
    for subdir_name in ['logprobs_top20', 'logprobs_full']:
        if (input_dir / subdir_name).exists():
            logprobs_subdir = subdir_name
            break

    if logprobs_subdir is None:
        raise FileNotFoundError(f"No logprobs directory found in {input_dir}")

    # Create logprobs output directory
    output_logprobs_dir = output_dir / logprobs_subdir
    output_logprobs_dir.mkdir(exist_ok=True)

    # Copy relevant npz files
    print(f"\nCopying {len(df_balanced)} npz files...")
    copied_files = 0
    for _, row in df_balanced.iterrows():
        src_path = input_dir / row['logprobs_file']
        dst_path = output_dir / row['logprobs_file']

        if src_path.exists():
            shutil.copy2(src_path, dst_path)
            copied_files += 1
        else:
            print(f"  Warning: Source file not found: {src_path}")

    print(f"Copied {copied_files} files")

    # Update binary_label for consistency with train script
    df_balanced['binary_label'] = (df_balanced['hallucinated'] == True).astype(int)

    # Save balanced metadata
    balanced_metadata_path = output_dir / 'metadata.csv'
    df_balanced.to_csv(balanced_metadata_path, index=False)
    print(f"\nSaved balanced metadata to: {balanced_metadata_path}")

    # Create summary
    summary = {
        'original_total': len(df),
        'original_abstained': int((df['abstained'] == True).sum()),
        'original_hallucinated': n_hallucinated,
        'original_not_hallucinated': n_not_hallucinated,
        'balanced_total': len(df_balanced),
        'balanced_hallucinated': int((df_balanced['hallucinated'] == True).sum()),
        'balanced_not_hallucinated': int((df_balanced['hallucinated'] == False).sum()),
        'minority_class_size': minority_size,
        'undersampled_class': majority_class,
        'random_seed': seed,
        'logprobs_mode': logprobs_subdir.replace('logprobs_', ''),
    }

    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to: {summary_path}")

    # Print final summary
    print(f"\n{'='*60}")
    print("Balanced Dataset Summary")
    print(f"{'='*60}")
    print(f"Total samples:        {summary['balanced_total']}")
    print(f"  Hallucinated:       {summary['balanced_hallucinated']} (50.0%)")
    print(f"  Not hallucinated:   {summary['balanced_not_hallucinated']} (50.0%)")
    print(f"  Abstained:          0 (filtered out)")
    print(f"\nReduction from original: {len(df)} → {len(df_balanced)} samples")
    print(f"Random seed: {seed}")
    print(f"{'='*60}\n")

    return df_balanced


def main():
    parser = argparse.ArgumentParser(
        description='Create a balanced dataset by undersampling the majority class',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Input directory containing metadata.csv and logprobs_top20/'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory for balanced dataset (default: input_dir_balanced)'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    # Set default output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = input_dir.parent / f"{input_dir.name}_balanced"

    print(f"{'='*60}")
    print("Creating Balanced Dataset")
    print(f"{'='*60}")
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Seed:   {args.seed}")
    print(f"{'='*60}\n")

    # Create balanced dataset
    df_balanced = create_balanced_dataset(
        input_dir=input_dir,
        output_dir=output_dir,
        seed=args.seed
    )

    print(f"Output files:")
    print(f"  {output_dir}/metadata.csv")
    print(f"  {output_dir}/summary.json")
    print(f"  {output_dir}/logprobs_top20/sample_*.npz ({len(df_balanced)} files)")
    print(f"\nTo train on balanced data:")
    print(f"  python train_hallucination_detector.py --data_dir {output_dir}")

    return 0


if __name__ == '__main__':
    exit(main())
