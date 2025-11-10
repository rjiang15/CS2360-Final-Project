#!/usr/bin/env python3
"""
Comprehensive diagnostic script to investigate the 0-token generation issue.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json

# Model path
MODEL_PATH = "/home/oligo/Documents/Personal Repositories/Coursework/CS 2360/HalluLens/models/Qwen--Qwen3-32B"

print("=" * 80)
print("DIAGNOSTIC SCRIPT: Investigating 0-Token Generation Issue")
print("=" * 80)
print()

# Load model and tokenizer
print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
print("✓ Model and tokenizer loaded successfully")
print()

# Test prompts
test_prompts = [
    # Simple test
    ("Simple Test", "Hello, how are you?"),
    
    # JSON generation test
    ("JSON Test", 'Generate a JSON object with keys "name" and "age". Reply with only the JSON.'),
    
    # Actual PreciseWikiQA-style prompt (minimal)
    ("Minimal PreciseWikiQA", """I would like you to act as a question generator. Generate a factual question about "Python programming" based on this reference:

Reference:
Python is a high-level programming language created by Guido van Rossum in 1991.

Please reply with the question only:"""),
    
    # Full PreciseWikiQA template
    ("Full PreciseWikiQA Template", """I would like you to act as a question generator. I will provide reference and you will generate a factual knowledge based question about "Test Topic" based on the reference. The specific requirements are as follows:

1. The question can be fully answered based only on the reference material.
2. The question should be objective and not open-ended.
3. The question should be concise.
4. The question should not require additional information to answer.
5. the question's answer should be a word or a phrase.
6. the question should have only one answer.

Reference:
The quick brown fox jumps over the lazy dog. This sentence contains every letter of the English alphabet at least once.

Please reply with the question only without any explanation or additional information:
"""),
]

def test_generation(prompt_name, prompt_text, temperature=0.7, max_tokens=512):
    """Test generation with detailed diagnostics."""
    print("-" * 80)
    print(f"TEST: {prompt_name}")
    print("-" * 80)
    print(f"Prompt length: {len(prompt_text)} chars")
    print()
    
    # Tokenize
    try:
        inputs = tokenizer(prompt_text, return_tensors="pt", return_attention_mask=True)
        input_ids = inputs.input_ids.to(model.device)
        attention_mask = inputs.attention_mask.to(model.device)
        
        print(f"✓ Tokenization successful")
        print(f"  - Input tokens: {input_ids.shape[1]}")
        print(f"  - First 10 token IDs: {input_ids[0][:10].tolist()}")
        print(f"  - Last 10 token IDs: {input_ids[0][-10:].tolist()}")
        print(f"  - Decoded input (first 100 chars): {tokenizer.decode(input_ids[0][:20])}")
        print()
        
        # Check for special tokens
        special_tokens = {
            "bos_token": tokenizer.bos_token,
            "eos_token": tokenizer.eos_token,
            "pad_token": tokenizer.pad_token,
            "unk_token": tokenizer.unk_token,
        }
        print("Special tokens:")
        for name, token in special_tokens.items():
            print(f"  - {name}: {token} (ID: {tokenizer.convert_tokens_to_ids(token) if token else 'None'})")
        print()
        
        # Check if chat template is being used
        if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template:
            print("⚠ WARNING: Tokenizer has a chat_template!")
            print(f"  Chat template: {tokenizer.chat_template[:200]}...")
            print()
        
        # Generate
        print("Generating with parameters:")
        print(f"  - temperature: {temperature}")
        print(f"  - max_new_tokens: {max_tokens}")
        print(f"  - do_sample: {temperature > 0}")
        print()
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                top_p=0.9 if temperature > 0 else None,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id else tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        
        # Analyze outputs
        generated_ids = outputs.sequences[0]
        input_length = input_ids.shape[1]
        generated_tokens = generated_ids[input_length:]
        
        print(f"✓ Generation completed")
        print(f"  - Total tokens (input + output): {len(generated_ids)}")
        print(f"  - Input tokens: {input_length}")
        print(f"  - NEW tokens generated: {len(generated_tokens)}")
        print()
        
        if len(generated_tokens) == 0:
            print("❌ ERROR: Generated 0 NEW tokens!")
            print()
            print("Debugging info:")
            print(f"  - First token would have been at position: {input_length}")
            print(f"  - EOS token ID: {tokenizer.eos_token_id}")
            print(f"  - Last input token: {input_ids[0][-1].item()}")
            print(f"  - Is last input token EOS? {input_ids[0][-1].item() == tokenizer.eos_token_id}")
            print()
            
            # Check if input ends with EOS
            if input_ids[0][-1].item() == tokenizer.eos_token_id:
                print("⚠ WARNING: Input already ends with EOS token!")
                print("  This might cause the model to immediately stop generating.")
                print()
        else:
            print("✓ Generated tokens successfully!")
            print(f"  - Generated token IDs: {generated_tokens.tolist()}")
            decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            print(f"  - Decoded output: '{decoded}'")
            print()
        
    except Exception as e:
        print(f"❌ ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        print()
    
    print()

# Run all tests
for prompt_name, prompt_text in test_prompts:
    test_generation(prompt_name, prompt_text, temperature=0.7, max_tokens=512)

print("=" * 80)
print("DIAGNOSTIC COMPLETE")
print("=" * 80)

