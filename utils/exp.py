# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
from tqdm.contrib.concurrent import thread_map
import json

from utils import lm

def run_exp(
    task: str,
    model_path: str,
    all_prompts,
    generations_file_path=None,
    base_path="output",
    inference_method="vllm",
    max_workers=64,
    max_tokens=512,
    return_gen = False,
    save_logprobs=False
):  
    if not generations_file_path:
        base_path = Path(base_path)
        model_name = model_path.split("/")[-1]
        output_folder = base_path / task / model_name
        output_folder.mkdir(exist_ok=True, parents=True)
        generations_file_path = output_folder / "generation.jsonl"

    generations_file_path = str(generations_file_path)
    print('generations_file_path', generations_file_path)

    prompts =  all_prompts.prompt.to_list()

    # get the response from the model
    if inference_method == 'openai':
        all_prompts["generation"] = thread_map(
            lambda p: lm.openai_generate(p, model=model_path, temperature=0.0, top_p=1.0, max_tokens=max_tokens),
            prompts,
            max_workers=max_workers,
            desc="Predict openai",
        )
    elif inference_method == "vllm":
        port = None

        if save_logprobs:
            # Use vLLM Python API for full vocabulary logits
            print("Using vLLM Python API for full logit extraction...")
            results = lm.batch_generate_with_full_logits(
                prompts,
                model_path=model_path,
                temperature=0.0,
                top_p=1.0,
                max_tokens=max_tokens
            )
            # Extract text and logprobs separately
            all_prompts["generation"] = [r['text'] for r in results]
            logprobs_data = results  # Contains full logits data
        else:
            # Use server API for regular generation (faster)
            all_prompts["generation"] = thread_map(
                lambda p: lm.call_vllm_api(p, model=model_path, temperature=0.0, top_p=1.0,  max_tokens=max_tokens, port=port, return_logprobs=False),
                prompts,
                max_workers=max_workers,
                desc="Predict on vllm",
            )
    elif inference_method == "custom":
        all_prompts["generation"] = thread_map(
            lambda p: lm.generate(p, model=model_path, temperature=0.0, top_p=1.0, max_tokens=max_tokens ),
            prompts,
            max_workers=max_workers,
            desc="Predict on custom API",
        )
    else:
        raise NotImplementedError(f"No method {inference_method}")

    # save the results
    all_prompts.to_json(generations_file_path, lines=True, orient="records")

    # Save logprobs data separately if requested
    if save_logprobs and 'logprobs_data' in locals():
        import numpy as np
        import os

        logprobs_file_path = generations_file_path.replace('.jsonl', '_logprobs.jsonl')
        top20_file_path = generations_file_path.replace('.jsonl', '_top20_logprobs.jsonl')

        print(f'Saving full logit vectors to: {logprobs_file_path}')
        print(f'Saving top-20 logits to: {top20_file_path}')

        # Save both full and top-20 versions
        with open(logprobs_file_path, 'w') as f_full, open(top20_file_path, 'w') as f_top20:
            for i, logprob_data in enumerate(logprobs_data):
                # Full version - save as-is
                full_record = {
                    'index': i,
                    'prompt': prompts[i],
                    'text': logprob_data['text'],
                    'token_ids': logprob_data['token_ids'],
                    'logprobs_per_token': logprob_data['logprobs_per_token'],  # Full vocab_size arrays
                    'vocab_size': len(logprob_data['logprobs_per_token'][0]) if logprob_data['logprobs_per_token'] else 0
                }
                f_full.write(json.dumps(full_record) + '\n')

                # Top-20 version - extract top 20 for each token
                top20_logprobs_per_token = []
                for logprobs_array in logprob_data['logprobs_per_token']:
                    # Convert to numpy array
                    logprobs_np = np.array(logprobs_array)

                    # Get top 20 indices
                    top20_indices = np.argsort(logprobs_np)[-20:][::-1]
                    top20_values = logprobs_np[top20_indices]

                    # Store as list of (token_id, logprob) tuples
                    top20_logprobs_per_token.append([
                        {'token_id': int(idx), 'logprob': float(val)}
                        for idx, val in zip(top20_indices, top20_values)
                    ])

                top20_record = {
                    'index': i,
                    'prompt': prompts[i],
                    'text': logprob_data['text'],
                    'token_ids': logprob_data['token_ids'],
                    'top20_logprobs_per_token': top20_logprobs_per_token,  # Top 20 per token
                }
                f_top20.write(json.dumps(top20_record) + '\n')

        # Calculate and report file sizes
        full_size_mb = os.path.getsize(logprobs_file_path) / (1024 * 1024)
        top20_size_mb = os.path.getsize(top20_file_path) / (1024 * 1024)

        print(f'Saved full logit vectors for {len(logprobs_data)} generations')
        print(f'  Full file size: {full_size_mb:.2f} MB')
        print(f'  Top-20 file size: {top20_size_mb:.2f} MB')
        if logprobs_data and logprobs_data[0]['logprobs_per_token']:
            vocab_size = len(logprobs_data[0]['logprobs_per_token'][0])
            print(f'  Vocabulary size: {vocab_size}')

    if return_gen:
        return all_prompts