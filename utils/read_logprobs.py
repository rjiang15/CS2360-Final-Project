"""
Helper script to read and work with saved logprobs data.

Example usage:
    python -m utils.read_logprobs --logprobs_file output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/generation_logprobs.jsonl
"""

import json
import argparse
import numpy as np


def load_logprobs(logprobs_file):
    """
    Load logprobs from a JSONL file.

    Returns:
        list: List of dicts, each containing:
            - index: Question index
            - prompt: The input prompt
            - text: Generated text
            - token_ids: List of generated token IDs
            - logprobs_per_token: List of dicts mapping token_id -> logprob for each position
    """
    logprobs_data = []
    with open(logprobs_file, 'r') as f:
        for line in f:
            logprobs_data.append(json.loads(line))
    return logprobs_data


def get_full_logits_for_position(logprobs_data, vocab_size=None):
    """
    Get full logit vector from stored data.

    Args:
        logprobs_data: Either a list (full vector) or dict (sparse) mapping token_id -> logprob
        vocab_size: Size of the vocabulary (auto-detected if logprobs_data is a list)

    Returns:
        numpy.ndarray: Full logit vector of shape (vocab_size,)
    """
    if isinstance(logprobs_data, list):
        # Already a full vector
        return np.array(logprobs_data)
    elif isinstance(logprobs_data, dict):
        # Sparse dict format - convert to full vector
        if vocab_size is None:
            raise ValueError("vocab_size must be specified for sparse dict format")
        full_logits = np.full(vocab_size, -np.inf)
        for token_id, logprob in logprobs_data.items():
            full_logits[int(token_id)] = logprob
        return full_logits
    else:
        raise ValueError(f"Unsupported logprobs_data type: {type(logprobs_data)}")


def analyze_generation(logprob_record, vocab_size=None):
    """
    Analyze a single generation with logprobs.

    Args:
        logprob_record: A single record from the logprobs file
        vocab_size: Vocabulary size (auto-detected from record if available)

    Returns:
        dict: Analysis containing:
            - num_tokens: Number of generated tokens
            - avg_logprob: Average logprob across all tokens
            - min_logprob: Minimum logprob (least confident token)
            - max_logprob: Maximum logprob (most confident token)
            - entropy_per_token: Entropy for each token position
    """
    logprobs_per_token = logprob_record['logprobs_per_token']
    token_ids = logprob_record['token_ids']

    # Auto-detect vocab_size from record
    if vocab_size is None and 'vocab_size' in logprob_record:
        vocab_size = logprob_record['vocab_size']

    if not logprobs_per_token:
        return None

    # Calculate statistics
    selected_logprobs = []
    entropies = []

    for i, (token_id, logprobs_data) in enumerate(zip(token_ids, logprobs_per_token)):
        # Convert to full array
        log_probs_array = get_full_logits_for_position(logprobs_data, vocab_size)

        # Get logprob of the selected token
        selected_logprob = log_probs_array[token_id]
        selected_logprobs.append(selected_logprob)

        # Calculate entropy from the full distribution
        # H = -sum(p * log(p))
        probs = np.exp(log_probs_array)
        # Filter out -inf values
        valid_mask = np.isfinite(log_probs_array)
        if valid_mask.any():
            valid_probs = probs[valid_mask]
            valid_log_probs = log_probs_array[valid_mask]
            # Normalize
            valid_probs = valid_probs / valid_probs.sum()
            entropy = -np.sum(valid_probs * valid_log_probs)
        else:
            entropy = 0.0
        entropies.append(entropy)

    return {
        'num_tokens': len(token_ids),
        'avg_logprob': np.mean(selected_logprobs),
        'min_logprob': np.min(selected_logprobs),
        'max_logprob': np.max(selected_logprobs),
        'selected_logprobs': selected_logprobs,
        'entropy_per_token': entropies,
        'avg_entropy': np.mean(entropies),
        'vocab_size': vocab_size or (len(logprobs_per_token[0]) if isinstance(logprobs_per_token[0], list) else None)
    }


def main():
    parser = argparse.ArgumentParser(description='Read and analyze logprobs data')
    parser.add_argument('--logprobs_file', type=str, required=True,
                        help='Path to logprobs JSONL file')
    parser.add_argument('--index', type=int, default=None,
                        help='Analyze specific generation by index (default: analyze all)')
    parser.add_argument('--vocab_size', type=int, default=128256,
                        help='Vocabulary size (default: 128256 for LLaMA-3.1)')
    args = parser.parse_args()

    # Load logprobs
    print(f"Loading logprobs from: {args.logprobs_file}")
    logprobs_data = load_logprobs(args.logprobs_file)
    print(f"Loaded {len(logprobs_data)} generations with logprobs")

    if args.index is not None:
        # Analyze specific generation
        if args.index >= len(logprobs_data):
            print(f"Error: Index {args.index} out of range (max: {len(logprobs_data)-1})")
            return

        record = logprobs_data[args.index]
        print(f"\n{'='*80}")
        print(f"Analysis for generation {args.index}")
        print(f"{'='*80}")
        print(f"Prompt: {record['prompt'][:100]}...")
        print(f"Generated text: {record['text']}")
        print(f"\nToken IDs: {record['token_ids']}")

        analysis = analyze_generation(record, args.vocab_size)
        if analysis:
            print(f"\nStatistics:")
            print(f"  Number of tokens: {analysis['num_tokens']}")
            print(f"  Vocabulary size: {analysis.get('vocab_size', 'unknown')}")
            print(f"  Average logprob: {analysis['avg_logprob']:.4f}")
            print(f"  Min logprob: {analysis['min_logprob']:.4f}")
            print(f"  Max logprob: {analysis['max_logprob']:.4f}")
            print(f"  Average entropy: {analysis['avg_entropy']:.4f}")

            print(f"\nPer-token analysis:")
            for i, (token_id, logprob, entropy) in enumerate(zip(
                record['token_ids'],
                analysis['selected_logprobs'],
                analysis['entropy_per_token']
            )):
                print(f"  Token {i}: ID={token_id}, logprob={logprob:.4f}, entropy={entropy:.4f}")
    else:
        # Analyze all generations
        print(f"\n{'='*80}")
        print(f"Summary statistics across all generations")
        print(f"{'='*80}")

        all_analyses = []
        for record in logprobs_data:
            analysis = analyze_generation(record, args.vocab_size)
            if analysis:
                all_analyses.append(analysis)

        if all_analyses:
            avg_tokens = np.mean([a['num_tokens'] for a in all_analyses])
            avg_logprob = np.mean([a['avg_logprob'] for a in all_analyses])
            avg_entropy = np.mean([a['avg_entropy'] for a in all_analyses])

            print(f"  Average tokens per generation: {avg_tokens:.2f}")
            print(f"  Average logprob: {avg_logprob:.4f}")
            print(f"  Average entropy: {avg_entropy:.4f}")

            print(f"\nUse --index N to analyze a specific generation in detail")


if __name__ == '__main__':
    main()
