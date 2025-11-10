#!/usr/bin/env python3
"""
Quick test to verify full logit vector extraction.
This should generate 1 response and verify the logit array has full vocab_size length.
"""

import sys
import json
import numpy as np
from utils.lm import batch_generate_with_full_logits

# Test configuration
MODEL_PATH = "models/Llama-3.1-8B-Instruct"
TEST_PROMPT = "What is the capital of France?"
MAX_TOKENS = 20

print("="*80)
print("LOGIT VECTOR EXTRACTION TEST")
print("="*80)
print(f"Model: {MODEL_PATH}")
print(f"Prompt: {TEST_PROMPT}")
print(f"Max tokens: {MAX_TOKENS}")
print()

try:
    # Generate with full logits
    print("Generating with full logit extraction...")
    results = batch_generate_with_full_logits(
        prompts=[TEST_PROMPT],
        model_path=MODEL_PATH,
        temperature=0.0,
        top_p=1.0,
        max_tokens=MAX_TOKENS
    )

    print("\n" + "="*80)
    print("VERIFICATION RESULTS")
    print("="*80)

    # Extract result
    result = results[0]

    # Basic info
    print(f"\nGenerated text: {result['text']}")
    print(f"Number of tokens: {len(result['token_ids'])}")
    print(f"Token IDs: {result['token_ids']}")

    # Verify logprobs structure
    logprobs_per_token = result['logprobs_per_token']
    print(f"\nNumber of logprob arrays: {len(logprobs_per_token)}")

    # Check first token's logprobs
    if logprobs_per_token:
        first_token_logprobs = logprobs_per_token[0]
        vocab_size = len(first_token_logprobs)

        print(f"\n✓ CRITICAL CHECK: Vocabulary size = {vocab_size}")

        if vocab_size == 128256:
            print("  ✓ PASS: Full 128,256-length logit vector confirmed!")
        else:
            print(f"  ✗ FAIL: Expected 128,256 but got {vocab_size}")
            sys.exit(1)

        # Check data type
        print(f"\n✓ Data type: {type(first_token_logprobs)}")
        print(f"  First element type: {type(first_token_logprobs[0])}")

        # Verify it's a probability distribution
        logprobs_array = np.array(first_token_logprobs)
        probs = np.exp(logprobs_array)
        prob_sum = probs.sum()

        print(f"\n✓ Probability distribution check:")
        print(f"  Sum of probabilities: {prob_sum:.6f}")
        print(f"  (Should be ≈ 1.0)")

        if abs(prob_sum - 1.0) < 0.01:
            print("  ✓ PASS: Valid probability distribution")
        else:
            print(f"  ✗ WARNING: Sum deviates from 1.0 by {abs(prob_sum - 1.0):.4f}")

        # Check selected token
        selected_token_id = result['token_ids'][0]
        selected_logprob = first_token_logprobs[selected_token_id]

        print(f"\n✓ Selected token verification:")
        print(f"  Token ID: {selected_token_id}")
        print(f"  Log probability: {selected_logprob:.6f}")
        print(f"  Probability: {np.exp(selected_logprob):.6f}")

        # Find top-5 alternatives
        top_k = 5
        top_indices = np.argsort(logprobs_array)[-top_k:][::-1]

        print(f"\n✓ Top-{top_k} most probable tokens:")
        for i, idx in enumerate(top_indices):
            prob = np.exp(logprobs_array[idx])
            print(f"  {i+1}. Token {idx}: logprob={logprobs_array[idx]:.4f}, prob={prob:.4f}")

        # Calculate entropy
        entropy = -np.sum(probs * logprobs_array)
        print(f"\n✓ Entropy: {entropy:.4f}")

        # Save test result
        test_output = {
            'index': 0,
            'prompt': TEST_PROMPT,
            'text': result['text'],
            'token_ids': result['token_ids'],
            'logprobs_per_token': result['logprobs_per_token'],
            'vocab_size': vocab_size
        }

        output_file = 'test_logits_output.json'
        with open(output_file, 'w') as f:
            json.dump(test_output, f, indent=2)

        import os
        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)

        print(f"\n✓ Output saved to: {output_file}")
        print(f"  File size: {file_size_mb:.2f} MB")
        print(f"  ({file_size_mb * 1000:.2f} MB per 1000 tokens estimated)")

    print("\n" + "="*80)
    print("TEST PASSED: Full logit vectors verified!")
    print("="*80)

except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
