#!/usr/bin/env python3
"""
Visualize logprobs data to understand patterns in hallucinations.

Usage:
    python -m utils.visualize_logprobs \
        --data_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/training_data_top20 \
        --sample_index 0
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style('whitegrid')


def plot_logprobs_heatmap(logprobs, title="Token-level Logprobs", save_path=None):
    """Plot heatmap of logprobs across sequence."""
    plt.figure(figsize=(14, 6))

    # Transpose to have tokens on x-axis
    plt.imshow(logprobs.T, aspect='auto', cmap='viridis', interpolation='nearest')
    plt.colorbar(label='Log Probability')
    plt.xlabel('Token Position', fontsize=12)
    plt.ylabel('Top-20 Rank', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to: {save_path}")
    else:
        plt.show()


def plot_confidence_over_time(logprobs, title="Confidence Over Generation", save_path=None):
    """Plot max logprob (confidence) for each token position."""
    max_logprobs = logprobs.max(axis=1)  # Max over top-20
    mean_logprobs = logprobs.mean(axis=1)  # Mean over top-20

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(max_logprobs, linewidth=2, color='#2E86AB')
    plt.xlabel('Token Position', fontsize=11)
    plt.ylabel('Max Log Probability', fontsize=11)
    plt.title('Peak Confidence', fontsize=12, fontweight='bold')
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(mean_logprobs, linewidth=2, color='#A23B72')
    plt.xlabel('Token Position', fontsize=11)
    plt.ylabel('Mean Log Probability (Top-20)', fontsize=11)
    plt.title('Average Confidence', fontsize=12, fontweight='bold')
    plt.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to: {save_path}")
    else:
        plt.show()


def plot_entropy_over_time(logprobs, title="Uncertainty Over Generation", save_path=None):
    """Compute and plot entropy for each token position."""
    # Convert logprobs to probs
    probs = np.exp(logprobs)
    probs = probs / probs.sum(axis=1, keepdims=True)

    # Compute entropy (only over top-20, not full vocab)
    entropy = -np.sum(probs * logprobs, axis=1)

    plt.figure(figsize=(12, 5))
    plt.plot(entropy, linewidth=2, color='#F18F01')
    plt.xlabel('Token Position', fontsize=12)
    plt.ylabel('Entropy (nats)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to: {save_path}")
    else:
        plt.show()


def compare_correct_vs_hallucinated(data_dir, num_samples=10, save_path=None):
    """Compare confidence patterns between correct and hallucinated samples."""
    data_dir = Path(data_dir)
    metadata = pd.read_csv(data_dir / 'metadata.csv')

    # Get samples
    correct_samples = metadata[metadata['label'] == 0].head(num_samples)
    hallucinated_samples = metadata[metadata['label'] == 1].head(num_samples)

    # Compute average max logprob for each group
    def get_avg_confidence(samples):
        all_confidences = []
        for _, row in samples.iterrows():
            data = np.load(data_dir / row['logprobs_file'])
            logprobs = data['top20_logprobs']
            max_logprobs = logprobs.max(axis=1)
            all_confidences.append(max_logprobs)
        return np.array(all_confidences)

    correct_conf = get_avg_confidence(correct_samples)
    halluc_conf = get_avg_confidence(hallucinated_samples)

    # Plot
    plt.figure(figsize=(14, 6))

    # Mean and std
    plt.subplot(1, 2, 1)
    correct_mean = correct_conf.mean(axis=0)
    correct_std = correct_conf.std(axis=0)
    halluc_mean = halluc_conf.mean(axis=0)
    halluc_std = halluc_conf.std(axis=0)

    positions = np.arange(len(correct_mean))
    plt.plot(positions, correct_mean, label='Correct', linewidth=2, color='#06A77D')
    plt.fill_between(positions, correct_mean - correct_std, correct_mean + correct_std,
                     alpha=0.2, color='#06A77D')

    plt.plot(positions, halluc_mean, label='Hallucinated', linewidth=2, color='#D62246')
    plt.fill_between(positions, halluc_mean - halluc_std, halluc_mean + halluc_std,
                     alpha=0.2, color='#D62246')

    plt.xlabel('Token Position', fontsize=11)
    plt.ylabel('Max Log Probability', fontsize=11)
    plt.title(f'Confidence: Correct vs Hallucinated (N={num_samples})', fontsize=12, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)

    # Distribution of average confidence
    plt.subplot(1, 2, 2)
    correct_avg = correct_conf.mean(axis=1)
    halluc_avg = halluc_conf.mean(axis=1)

    plt.hist(correct_avg, bins=15, alpha=0.7, label='Correct', color='#06A77D', edgecolor='black')
    plt.hist(halluc_avg, bins=15, alpha=0.7, label='Hallucinated', color='#D62246', edgecolor='black')

    plt.xlabel('Average Max Log Probability', fontsize=11)
    plt.ylabel('Count', fontsize=11)
    plt.title('Distribution of Average Confidence', fontsize=12, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to: {save_path}")
    else:
        plt.show()


def print_sample_info(metadata, row, data):
    """Print detailed information about a sample."""
    print("\n" + "="*70)
    print(f"Sample {row['index']}: {row['label_name'].upper()}")
    print("="*70)
    print(f"Abstained:     {row['abstained']}")
    print(f"Hallucinated:  {row['hallucinated']}")
    print(f"Correctness:   {row['correctness']}")
    print(f"Num Tokens:    {row['num_tokens']}")
    print(f"Vocab Size:    {row['vocab_size']}")
    print(f"\nPrompt (truncated):")
    print(f"  {row['prompt']}")
    print(f"\nGenerated Text (truncated):")
    print(f"  {row['text']}")

    # Logprob statistics
    logprobs = data['top20_logprobs']
    max_logprobs = logprobs.max(axis=1)
    mean_logprobs = logprobs.mean(axis=1)

    print(f"\nLogprob Statistics:")
    print(f"  Max confidence:  {max_logprobs.max():.4f}")
    print(f"  Min confidence:  {max_logprobs.min():.4f}")
    print(f"  Mean confidence: {max_logprobs.mean():.4f}")
    print(f"  Std confidence:  {max_logprobs.std():.4f}")

    # Entropy
    probs = np.exp(logprobs)
    probs = probs / probs.sum(axis=1, keepdims=True)
    entropy = -np.sum(probs * logprobs, axis=1)

    print(f"\nUncertainty (Entropy):")
    print(f"  Mean entropy:    {entropy.mean():.4f} nats")
    print(f"  Max entropy:     {entropy.max():.4f} nats")
    print(f"  Min entropy:     {entropy.min():.4f} nats")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Visualize logprobs data')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to training_data directory')
    parser.add_argument('--sample_index', type=int, default=None,
                       help='Specific sample to visualize (default: plot comparison)')
    parser.add_argument('--compare_samples', type=int, default=10,
                       help='Number of samples for comparison plot')
    parser.add_argument('--output_dir', type=str, default='./plots',
                       help='Directory to save plots')
    parser.add_argument('--show', action='store_true',
                       help='Show plots interactively (default: save only)')

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Load metadata
    metadata = pd.read_csv(data_dir / 'metadata.csv')
    print(f"\nLoaded {len(metadata)} samples from {data_dir}")

    # Print dataset overview
    print(f"\nDataset Overview:")
    print(f"  Total samples:     {len(metadata)}")
    print(f"  Correct:           {(metadata['label'] == 0).sum()} ({(metadata['label'] == 0).mean()*100:.1f}%)")
    print(f"  Hallucinated:      {(metadata['label'] == 1).sum()} ({(metadata['label'] == 1).mean()*100:.1f}%)")
    print(f"  Abstained:         {(metadata['label'] == 2).sum()} ({(metadata['label'] == 2).mean()*100:.1f}%)")

    if args.sample_index is not None:
        # Visualize specific sample
        row = metadata.iloc[args.sample_index]
        data = np.load(data_dir / row['logprobs_file'])
        logprobs = data['top20_logprobs']

        print_sample_info(metadata, row, data)

        # Create plots
        save_prefix = output_dir / f"sample_{args.sample_index:05d}"

        plot_logprobs_heatmap(
            logprobs,
            title=f"Sample {args.sample_index} - {row['label_name'].title()}",
            save_path=None if args.show else f"{save_prefix}_heatmap.png"
        )

        plot_confidence_over_time(
            logprobs,
            title=f"Sample {args.sample_index} - Confidence",
            save_path=None if args.show else f"{save_prefix}_confidence.png"
        )

        plot_entropy_over_time(
            logprobs,
            title=f"Sample {args.sample_index} - Uncertainty",
            save_path=None if args.show else f"{save_prefix}_entropy.png"
        )

    else:
        # Compare correct vs hallucinated
        print(f"\nGenerating comparison plots (N={args.compare_samples} per class)...")

        compare_correct_vs_hallucinated(
            data_dir,
            num_samples=args.compare_samples,
            save_path=None if args.show else output_dir / "comparison_correct_vs_hallucinated.png"
        )

    if not args.show:
        print(f"\n✓ All plots saved to: {output_dir}")
    else:
        print("\nShowing plots...")


if __name__ == '__main__':
    main()
