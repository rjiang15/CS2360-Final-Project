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
    save_logprobs=False,
    save_top20_only=False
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
            # Use transformers library for full vocabulary logits extraction
            # Files are written incrementally to avoid OOM
            print("Using transformers library for logit extraction...")

            top20_file_path = generations_file_path.replace('.jsonl', '_top20_logprobs.jsonl')

            if save_top20_only:
                logprobs_file_path = None
                print(f'Writing top-20 logits only to: {top20_file_path}')
            else:
                logprobs_file_path = generations_file_path.replace('.jsonl', '_logprobs.jsonl')
                print(f'Writing full logit vectors incrementally to: {logprobs_file_path}')
                print(f'Writing top-20 logits incrementally to: {top20_file_path}')

            results = lm.batch_generate_with_full_logits(
                prompts,
                model_path=model_path,
                temperature=0.0,
                top_p=1.0,
                max_tokens=max_tokens,
                logprobs_file=logprobs_file_path,
                top20_file=top20_file_path
            )
            # Extract text only (logprobs already written to disk)
            all_prompts["generation"] = [r['text'] for r in results]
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

    # Report logprobs file sizes if saved
    if save_logprobs:
        import os

        top20_file_path = generations_file_path.replace('.jsonl', '_top20_logprobs.jsonl')

        print(f'\nLogprobs files saved successfully:')

        if not save_top20_only:
            logprobs_file_path = generations_file_path.replace('.jsonl', '_logprobs.jsonl')
            # Calculate and report file sizes (files already written incrementally)
            if os.path.exists(logprobs_file_path):
                full_size_mb = os.path.getsize(logprobs_file_path) / (1024 * 1024)
                print(f'  Full file: {logprobs_file_path} ({full_size_mb:.2f} MB)')

        if os.path.exists(top20_file_path):
            top20_size_mb = os.path.getsize(top20_file_path) / (1024 * 1024)
            print(f'  Top-20 file: {top20_file_path} ({top20_size_mb:.2f} MB)')

    if return_gen:
        return all_prompts