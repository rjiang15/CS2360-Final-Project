# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import openai

'''
NOTE: 
    Available functions:
        - call_vllm_api: using vllm self-served models
        - openai_generate: using openai models
'''
########################################################################################################
def custom_api(prompt, model, temperature=0.0, top_p=1.0, max_tokens=512):

    raise NotImplementedError()

def generate(prompt, model, temperature=0.0, top_p=1.0, max_tokens=512, port=None, i=0):

    # TODO: You need to use your own inference method
    # return custom_api(prompt, model, temperature, top_p, max_tokens, port)
    return call_vllm_api(prompt, model, temperature, top_p, max_tokens, port, i)

CUSTOM_SERVER = "0.0.0.0" # you may need to change the port

model_map = {   'meta-llama/Llama-3.1-405B-Instruct-FP8': {'name': 'llama3.1_405B',
                                                            'server_urls': [f"http://{CUSTOM_SERVER}:8000/v1"]},
                'meta-llama/Llama-3.3-70B-Instruct': {'name': 'llama3.3_70B',
                                                    'server_urls': [f"http://{CUSTOM_SERVER}:8000/v1"]},
                'meta-llama/Llama-3.1-70B-Instruct': {'name': 'llama3.1_70B',
                                                        'server_urls': [f"http://{CUSTOM_SERVER}:8000/v1"],
                                                    },
                'meta-llama/Llama-3.1-8B-Instruct': {'name': 'llama3.1_8B',
                                                        'server_urls': [f"http://{CUSTOM_SERVER}:8001/v1"],  # Port 8001 for test model
                                                    },
                'mistralai/Mistral-7B-Instruct-v0.2': {'name': 'mistral7B',
                                                        'server_urls': [f"http://{CUSTOM_SERVER}:8000/v1"],
                                                    },
                "mistralai/Mistral-Nemo-Instruct-2407": {'name': 'Mistral-Nemo-Instruct-2407',
                                                        'server_urls': [f"http://{CUSTOM_SERVER}:8000/v1"],
                                                    },
                'Qwen/Qwen3-32B': {'name': 'qwen3_32B',
                                   'server_urls': [f"http://{CUSTOM_SERVER}:8002/v1"],  # Port 8002 for evaluator
                                   'thinking_disabled': True  # Disable thinking mode for Qwen
                                  },
                'hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4': {'name': 'llama3.1_70B_awq',
                                                                         'server_urls': [f"http://{CUSTOM_SERVER}:8002/v1"],
                                                                        },

            }
########################################################################################################

def call_vllm_api(prompt, model, temperature=0.0, top_p=1.0, max_tokens=512, port=None, i=0, return_logprobs=False):
    if port == None:
        port = model_map[model]["server_urls"][i]

    client = openai.OpenAI(
        base_url=f"{port}",
        api_key="NOT A REAL KEY",
    )

    # Check if thinking should be disabled for this model (e.g., Qwen)
    extra_params = {}
    if model in model_map and model_map[model].get('thinking_disabled', False):
        extra_params['extra_body'] = {"thinking": "disabled"}

    # Add logprobs parameter if requested - request full logits via extra_body
    if return_logprobs:
        extra_params['logprobs'] = True
        extra_params['top_logprobs'] = 20  # Return top 20 logprobs for each token
        # Request full logits through vLLM's extra parameters
        if 'extra_body' not in extra_params:
            extra_params['extra_body'] = {}
        extra_params['extra_body']['logprobs'] = max_tokens  # Request all logprobs

    chat_completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user","content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        **extra_params
    )

    if return_logprobs:
        # Return both text and logprobs
        return {
            'text': chat_completion.choices[0].message.content,
            'logprobs': chat_completion.choices[0].logprobs
        }
    else:
        return chat_completion.choices[0].message.content

def call_vllm_with_full_logits(prompt, model, temperature=0.0, top_p=1.0, max_tokens=512, port=None, i=0):
    """
    Call vLLM server API to get logit distributions for each generated token.
    Returns the top logprobs available from the server.
    Note: vLLM's API returns top-k logprobs, not full vocabulary logits by default.
    """
    import requests

    if port == None:
        port = model_map[model]["server_urls"][i]

    # Use vLLM's completions endpoint
    url = f"{port}/completions"

    # Format the request for vLLM API
    headers = {"Content-Type": "application/json"}
    data = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "logprobs": 5,  # Number of top logprobs to return per token (max typically 20)
    }

    response = requests.post(url, headers=headers, json=data)
    response.raise_for_status()
    result = response.json()

    choice = result['choices'][0]

    return {
        'text': choice['text'],
        'logprobs': choice.get('logprobs', {}),  # Contains token_logprobs, tokens, text_offset, top_logprobs
        'finish_reason': choice.get('finish_reason', '')
    }

def batch_generate_with_full_logits(prompts, model_path, temperature=0.0, top_p=1.0, max_tokens=512):
    """
    Generate text with FULL vocabulary logit vectors (all 128256 tokens for LLaMA-3.1).

    This uses transformers library to access raw model logits before sampling.
    vLLM's API only supports top-k logprobs, so we need direct model access.

    Returns a list of dicts with 'text', 'token_ids', and 'logits_per_token'
    where logits_per_token contains full vocab_size logit vectors for each position.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm
    import os

    # Map model identifiers to local paths if needed
    local_model_path = model_path
    if model_path == "meta-llama/Llama-3.1-8B-Instruct":
        # Check if local model exists
        candidate_path = "models/meta-llama--Llama-3.1-8B-Instruct"
        if os.path.exists(candidate_path):
            local_model_path = candidate_path
            print(f"Using local model at: {local_model_path}")

    print(f"Loading model {local_model_path} for full logit extraction...")

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(local_model_path)
    model = AutoModelForCausalLM.from_pretrained(
        local_model_path,
        dtype=torch.float16,
        device_map="auto",
    )
    model.eval()

    vocab_size = model.config.vocab_size
    print(f"Vocabulary size: {vocab_size}")

    results = []

    for prompt in tqdm(prompts, desc="Generating with full logits"):
        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_ids = inputs["input_ids"]

        # Storage for generated tokens and logits
        generated_ids = []
        all_logits = []  # Full vocab_size logits for each position

        # Generate token by token to capture logits
        past_key_values = None
        current_input_ids = input_ids

        with torch.no_grad():
            for _ in range(max_tokens):
                # Forward pass
                outputs = model(
                    input_ids=current_input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                )

                # Get logits for next token (last position)
                next_token_logits = outputs.logits[:, -1, :]  # Shape: (1, vocab_size)

                # Apply temperature
                if temperature > 0:
                    next_token_logits = next_token_logits / temperature

                # Save full logit vector (convert to CPU numpy for storage)
                all_logits.append(next_token_logits[0].cpu().float().numpy())

                # Sample next token
                if temperature == 0:
                    next_token = torch.argmax(next_token_logits, dim=-1)
                else:
                    probs = torch.softmax(next_token_logits, dim=-1)
                    # Apply top_p filtering if needed
                    if top_p < 1.0:
                        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
                        mask = cumsum_probs > top_p
                        mask[..., 0] = False  # Keep at least one token
                        sorted_probs[mask] = 0
                        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                        next_token = sorted_indices.gather(-1, torch.multinomial(sorted_probs, 1))
                    else:
                        next_token = torch.multinomial(probs, 1)

                generated_ids.append(next_token.item())

                # Check for EOS
                if next_token.item() == tokenizer.eos_token_id:
                    break

                # Update for next iteration
                current_input_ids = next_token.unsqueeze(0)
                past_key_values = outputs.past_key_values

        # Decode generated text
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Convert logits to log probabilities for consistency with vLLM format
        logprobs_per_token = []
        for logits in all_logits:
            # Convert logits to log probs: log(softmax(logits))
            logits_tensor = torch.from_numpy(logits)
            log_probs = torch.log_softmax(logits_tensor, dim=0)

            # Store as dict mapping ALL token_ids to their logprobs
            # For efficiency, we store the full numpy array instead of dict
            logprobs_per_token.append(log_probs.numpy().tolist())

        results.append({
            'text': generated_text,
            'token_ids': generated_ids,
            'logprobs_per_token': logprobs_per_token,  # List of full vocab_size arrays
        })

    # Clean up
    del model
    torch.cuda.empty_cache()

    return results

def openai_generate(prompt, model, temperature=0.0, top_p=1.0, max_tokens=512):
    # Create a client object
    client = openai.OpenAI(
        api_key=os.environ["OPENAI_KEY"],
    )
    chat_completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    return chat_completion.choices[0].message.content
