#!/usr/bin/env python3
"""
Prepare logprobs and evaluation data for neural network training.

This script combines generation_logprobs.jsonl (or top20 variant) with eval_results.json
to create training-ready datasets in multiple formats.

Usage:
    # Use top-20 logprobs (smaller, faster, good for most use cases)
    python -m utils.prepare_training_data \
        --output_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct \
        --use_top20

    # Use full vocabulary logprobs (memory-intensive)
    python -m utils.prepare_training_data \
        --output_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct \
        --use_full

    # Custom output path
    python -m utils.prepare_training_data \
        --output_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct \
        --output_path ./training_data \
        --use_top20
"""

import json
import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm
import pandas as pd


def load_eval_results(eval_results_path: str) -> Dict:
    """Load evaluation results JSON."""
    with open(eval_results_path, 'r') as f:
        return json.load(f)


def process_logprobs_streaming(
    logprobs_path: str,
    eval_results: Dict,
    output_dir: Path,
    use_full: bool = False,
    compression_level: int = 0
) -> pd.DataFrame:
    """
    Process logprobs file line-by-line to avoid memory issues.

    Creates:
    - metadata.csv: Index, labels, text metadata
    - logprobs_*.npz: Numpy arrays of logprobs (per-sample files)
    - summary.json: Dataset statistics

    Args:
        logprobs_path: Path to generation_logprobs.jsonl or generation_top20_logprobs.jsonl
        eval_results: Dictionary from eval_results.json
        output_dir: Directory to save processed data
        use_full: If True, save full vocab logprobs; if False, save top-20
        compression_level: Compression level (0-9). 0=no compression, 9=max compression.
                          Higher compression = smaller files but slower I/O.

    Returns:
        DataFrame with metadata
    """
    import os
    import gc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectory for logprobs arrays
    logprobs_dir = output_dir / ('logprobs_full' if use_full else 'logprobs_top20')
    logprobs_dir.mkdir(exist_ok=True)

    print(f"Processing logprobs from: {logprobs_path}")
    print(f"Saving to: {output_dir}")
    print(f"Mode: {'Full vocabulary' if use_full else 'Top-20 tokens'}")
    print(f"Compression level: {compression_level} (0=none, 9=max)")

    # Estimate disk space requirements
    if use_full:
        # Full vocab: ~256 tokens × 128,256 vocab × 4 bytes/float32 = ~131 MB per sample uncompressed
        # With compression level 6, expect ~50-70% reduction
        estimated_size_mb = 200 * 131 * (1 - compression_level * 0.07)  # Rough estimate
        print(f"\n⚠️  DISK SPACE WARNING:")
        print(f"   Full vocabulary logprobs are VERY large!")
        print(f"   Estimated disk space needed: ~{estimated_size_mb/1024:.1f} GB")
        print(f"   (Compression level {compression_level} applied)")
        print(f"   Processing 126GB input file...\n")
    print()

    metadata_records = []
    abstained_list = eval_results.get('abstantion', [])
    hallucinated_list = eval_results.get('halu_test_res', [])
    correctness_list = eval_results.get('is_hallucinated_raw_generation', [])

    # Count total lines for progress bar
    with open(logprobs_path, 'r') as f:
        total_samples = sum(1 for _ in f)
    print(f"Found {total_samples} samples to process")

    # Process line by line
    with open(logprobs_path, 'r') as f:
        for line_num, line in enumerate(tqdm(f, total=total_samples, desc="Processing samples")):
            data = json.loads(line)

            index = data['index']
            prompt = data['prompt']
            text = data['text']
            token_ids = data['token_ids']
            num_tokens = len(token_ids)

            # Get labels from eval results
            abstained = abstained_list[index] if index < len(abstained_list) else None
            hallucinated = hallucinated_list[index] if index < len(hallucinated_list) else None
            correct = correctness_list[index] if index < len(correctness_list) else None

            # Determine final label (for classification)
            # Label encoding: 0 = correct, 1 = hallucinated, 2 = abstained
            if abstained:
                label = 2
                label_name = 'abstained'
            elif correct == 'CORRECT':
                label = 0
                label_name = 'correct'
            else:
                label = 1
                label_name = 'hallucinated'

            # Extract logprobs based on mode
            if use_full:
                # Full vocabulary logprobs
                logprobs_data = data.get('logprobs_per_token', [])
                if logprobs_data:
                    # Convert to numpy array: shape (num_tokens, vocab_size)
                    logprobs_array = np.array(logprobs_data, dtype=np.float32)
                    vocab_size = data.get('vocab_size', logprobs_array.shape[1])
                else:
                    logprobs_array = np.array([])
                    vocab_size = 0

                # Save as npz (one file per sample to avoid loading all into memory)
                npz_path = logprobs_dir / f'sample_{index:05d}.npz'

                # Use compression if level > 0
                if compression_level > 0:
                    # numpy's savez_compressed doesn't allow custom level, so we use savez
                    # and rely on the underlying gzip compression
                    np.savez_compressed(
                        npz_path,
                        logprobs=logprobs_array,
                        token_ids=np.array(token_ids, dtype=np.int32),
                        vocab_size=vocab_size
                    )
                else:
                    # No compression
                    np.savez(
                        npz_path,
                        logprobs=logprobs_array,
                        token_ids=np.array(token_ids, dtype=np.int32),
                        vocab_size=vocab_size
                    )

                logprobs_file = str(npz_path.relative_to(output_dir))

                # Free memory immediately
                del logprobs_array
                gc.collect()

            else:
                # Top-20 logprobs (more compact)
                top20_data = data.get('top20_logprobs_per_token', [])

                if top20_data:
                    # Convert to structured format
                    # Each position has list of {token_id, logprob} dicts
                    top20_token_ids = []
                    top20_logprobs = []

                    for pos_data in top20_data:
                        token_ids_pos = [item['token_id'] for item in pos_data]
                        logprobs_pos = [item['logprob'] for item in pos_data]
                        top20_token_ids.append(token_ids_pos)
                        top20_logprobs.append(logprobs_pos)

                    # Convert to numpy: shape (num_tokens, 20)
                    top20_token_ids = np.array(top20_token_ids, dtype=np.int32)
                    top20_logprobs = np.array(top20_logprobs, dtype=np.float32)
                else:
                    top20_token_ids = np.array([])
                    top20_logprobs = np.array([])

                # Save as npz
                npz_path = logprobs_dir / f'sample_{index:05d}.npz'

                # Use compression if level > 0
                if compression_level > 0:
                    np.savez_compressed(
                        npz_path,
                        top20_token_ids=top20_token_ids,
                        top20_logprobs=top20_logprobs,
                        token_ids=np.array(token_ids, dtype=np.int32)
                    )
                else:
                    np.savez(
                        npz_path,
                        top20_token_ids=top20_token_ids,
                        top20_logprobs=top20_logprobs,
                        token_ids=np.array(token_ids, dtype=np.int32)
                    )

                logprobs_file = str(npz_path.relative_to(output_dir))
                vocab_size = data.get('vocab_size', 128256)

                # Free memory
                del top20_token_ids, top20_logprobs
                gc.collect()

            # Store metadata
            metadata_records.append({
                'index': index,
                'num_tokens': num_tokens,
                'abstained': abstained,
                'hallucinated': hallucinated,
                'correctness': correct,
                'label': label,
                'label_name': label_name,
                'prompt_length': len(prompt),
                'text_length': len(text),
                'logprobs_file': logprobs_file,
                'vocab_size': vocab_size,
                # Store text fields for reference (optional - can be large)
                'prompt': prompt[:200] + '...' if len(prompt) > 200 else prompt,  # Truncate
                'text': text[:200] + '...' if len(text) > 200 else text,  # Truncate
            })

    # Create metadata DataFrame
    df = pd.DataFrame(metadata_records)

    # Save metadata CSV
    metadata_path = output_dir / 'metadata.csv'
    df.to_csv(metadata_path, index=False)
    print(f"\n✓ Saved metadata to: {metadata_path}")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {list(df.columns)}")

    # Calculate actual disk usage
    total_size_bytes = sum(f.stat().st_size for f in logprobs_dir.glob('*.npz'))
    total_size_mb = total_size_bytes / (1024 * 1024)

    # Save summary statistics
    summary = {
        'total_samples': len(df),
        'num_correct': int((df['label'] == 0).sum()),
        'num_hallucinated': int((df['label'] == 1).sum()),
        'num_abstained': int((df['label'] == 2).sum()),
        'avg_tokens_per_sample': float(df['num_tokens'].mean()),
        'max_tokens': int(df['num_tokens'].max()),
        'min_tokens': int(df['num_tokens'].min()),
        'vocab_size': int(df['vocab_size'].iloc[0]) if len(df) > 0 else 0,
        'logprobs_mode': 'full' if use_full else 'top20',
        'compression_level': compression_level,
        'total_size_mb': float(total_size_mb),
        'avg_size_per_sample_mb': float(total_size_mb / len(df)) if len(df) > 0 else 0,
        'correctness_rate': float((df['label'] == 0).sum() / len(df)) if len(df) > 0 else 0,
        'hallucination_rate': float((df['label'] == 1).sum() / len(df)) if len(df) > 0 else 0,
        'abstention_rate': float((df['label'] == 2).sum() / len(df)) if len(df) > 0 else 0,
    }

    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n✓ Saved summary to: {summary_path}")

    # Print summary
    print(f"\n{'='*60}")
    print("Dataset Summary:")
    print(f"{'='*60}")
    print(f"Total samples:        {summary['total_samples']}")
    print(f"  Correct:            {summary['num_correct']} ({summary['correctness_rate']:.1%})")
    print(f"  Hallucinated:       {summary['num_hallucinated']} ({summary['hallucination_rate']:.1%})")
    print(f"  Abstained:          {summary['num_abstained']} ({summary['abstention_rate']:.1%})")
    print(f"\nTokens per sample:")
    print(f"  Average:            {summary['avg_tokens_per_sample']:.1f}")
    print(f"  Min:                {summary['min_tokens']}")
    print(f"  Max:                {summary['max_tokens']}")
    print(f"\nVocabulary size:      {summary['vocab_size']}")
    print(f"Logprobs mode:        {summary['logprobs_mode']}")
    print(f"Compression level:    {summary['compression_level']}")
    print(f"\nDisk usage:")
    if summary['total_size_mb'] < 1024:
        print(f"  Total:              {summary['total_size_mb']:.1f} MB")
        print(f"  Per sample:         {summary['avg_size_per_sample_mb']:.2f} MB")
    else:
        print(f"  Total:              {summary['total_size_mb']/1024:.2f} GB")
        print(f"  Per sample:         {summary['avg_size_per_sample_mb']:.2f} MB")
    print(f"{'='*60}\n")

    return df


def create_pytorch_dataset_example(output_dir: Path, use_full: bool = False):
    """
    Create example PyTorch Dataset class code.
    """
    code = f'''
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path


class HallucinationDataset(Dataset):
    """
    PyTorch Dataset for hallucination detection using logprobs.

    Usage:
        dataset = HallucinationDataset('{output_dir}')
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

        for batch in dataloader:
            logprobs = batch['logprobs']  # Shape: (batch, max_tokens, {'vocab_size' if use_full else '20'})
            labels = batch['label']        # Shape: (batch,) - 0=correct, 1=hallucinated, 2=abstained
            # Your training code here
    """

    def __init__(self, data_dir: str, max_tokens: int = 256):
        self.data_dir = Path(data_dir)
        self.max_tokens = max_tokens
        self.use_full = {use_full}

        # Load metadata
        self.metadata = pd.read_csv(self.data_dir / 'metadata.csv')
        print(f"Loaded {{len(self.metadata)}} samples")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]

        # Load logprobs from npz file
        npz_path = self.data_dir / row['logprobs_file']
        data = np.load(npz_path)

        token_ids = data['token_ids']
        num_tokens = len(token_ids)

        if self.use_full:
            # Full vocabulary logprobs
            logprobs = data['logprobs']  # Shape: (num_tokens, vocab_size)

            # Pad to max_tokens
            if num_tokens < self.max_tokens:
                padding = np.zeros((self.max_tokens - num_tokens, logprobs.shape[1]), dtype=np.float32)
                logprobs = np.vstack([logprobs, padding])
            else:
                logprobs = logprobs[:self.max_tokens]

        else:
            # Top-20 logprobs
            top20_logprobs = data['top20_logprobs']  # Shape: (num_tokens, 20)

            # Pad to max_tokens
            if num_tokens < self.max_tokens:
                padding = np.zeros((self.max_tokens - num_tokens, 20), dtype=np.float32)
                top20_logprobs = np.vstack([top20_logprobs, padding])
            else:
                top20_logprobs = top20_logprobs[:self.max_tokens]

            logprobs = top20_logprobs

        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = np.zeros(self.max_tokens, dtype=np.float32)
        attention_mask[:min(num_tokens, self.max_tokens)] = 1.0

        return {{
            'logprobs': torch.from_numpy(logprobs),
            'attention_mask': torch.from_numpy(attention_mask),
            'token_ids': torch.from_numpy(token_ids[:self.max_tokens] if num_tokens > self.max_tokens else np.pad(token_ids, (0, self.max_tokens - num_tokens))),
            'label': torch.tensor(int(row['label']), dtype=torch.long),
            'abstained': torch.tensor(bool(row['abstained']), dtype=torch.bool),
            'hallucinated': torch.tensor(bool(row['hallucinated']), dtype=torch.bool),
            'num_tokens': torch.tensor(num_tokens, dtype=torch.long),
            'index': torch.tensor(row['index'], dtype=torch.long),
        }}


# Example usage
if __name__ == '__main__':
    dataset = HallucinationDataset('{output_dir}')

    # Get first sample
    sample = dataset[0]
    print(f"Logprobs shape: {{sample['logprobs'].shape}}")
    print(f"Label: {{sample['label'].item()}} (0=correct, 1=hallucinated, 2=abstained)")
    print(f"Num tokens: {{sample['num_tokens'].item()}}")

    # Create dataloader
    from torch.utils.data import DataLoader
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    batch = next(iter(dataloader))
    print(f"\\nBatch logprobs shape: {{batch['logprobs'].shape}}")
    print(f"Batch labels shape: {{batch['label'].shape}}")
'''

    example_path = output_dir / 'pytorch_dataset_example.py'
    with open(example_path, 'w') as f:
        f.write(code)

    print(f"✓ Created PyTorch Dataset example: {example_path}")
    print(f"  Run: python {example_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Prepare logprobs and evaluation data for neural network training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory containing generation_logprobs.jsonl and eval_results.json'
    )

    parser.add_argument(
        '--output_path',
        type=str,
        default=None,
        help='Custom output path for processed data (default: output_dir/training_data/)'
    )

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        '--use_full',
        action='store_true',
        help='Use full vocabulary logprobs (126GB file, memory-intensive)'
    )
    mode_group.add_argument(
        '--use_top20',
        action='store_true',
        help='Use top-20 logprobs (51MB file, recommended)'
    )

    parser.add_argument(
        '--compression_level',
        type=int,
        default=0,
        choices=range(0, 10),
        help='Compression level (0-9). 0=none, 9=maximum. Default: 6. '
             'Higher compression = smaller files but slower I/O.'
    )

    args = parser.parse_args()

    # Determine paths
    output_dir = Path(args.output_dir)

    if args.use_full:
        logprobs_path = output_dir / 'generation_logprobs.jsonl'
        mode = 'full'
    else:
        logprobs_path = output_dir / 'generation_top20_logprobs.jsonl'
        mode = 'top20'

    eval_results_path = output_dir / 'eval_results.json'

    # Validate inputs
    if not logprobs_path.exists():
        print(f"ERROR: Logprobs file not found: {logprobs_path}")
        return 1

    if not eval_results_path.exists():
        print(f"ERROR: Eval results file not found: {eval_results_path}")
        return 1

    # Set output directory
    if args.output_path:
        processed_output_dir = Path(args.output_path)
    else:
        processed_output_dir = output_dir / f'training_data_{mode}'

    print(f"{'='*60}")
    print("Preparing Training Data")
    print(f"{'='*60}")
    print(f"Input directory:   {output_dir}")
    print(f"Logprobs file:     {logprobs_path.name}")
    print(f"Eval results:      {eval_results_path.name}")
    print(f"Output directory:  {processed_output_dir}")
    print(f"Mode:              {mode}")
    print(f"Compression:       level {args.compression_level} (0=none, 9=max)")
    print(f"{'='*60}\n")

    # Load evaluation results
    eval_results = load_eval_results(eval_results_path)

    # Process logprobs
    df = process_logprobs_streaming(
        logprobs_path=str(logprobs_path),
        eval_results=eval_results,
        output_dir=processed_output_dir,
        use_full=args.use_full,
        compression_level=args.compression_level
    )

    # Create PyTorch dataset example
    create_pytorch_dataset_example(processed_output_dir, use_full=args.use_full)

    print(f"\n{'='*60}")
    print("✓ Data preparation complete!")
    print(f"{'='*60}")
    print(f"\nOutput files:")
    print(f"  {processed_output_dir}/metadata.csv")
    print(f"  {processed_output_dir}/summary.json")
    print(f"  {processed_output_dir}/logprobs_{mode}/sample_*.npz ({len(df)} files)")
    print(f"  {processed_output_dir}/pytorch_dataset_example.py")
    print(f"\nNext steps:")
    print(f"  1. Review summary.json for dataset statistics")
    print(f"  2. Use pytorch_dataset_example.py to load data in PyTorch")
    print(f"  3. Train your hallucination detection model!")
    print(f"{'='*60}\n")

    return 0


if __name__ == '__main__':
    exit(main())
