#!/usr/bin/env python3
"""
Quick test to see what Qwen is generating for answerability checks
"""
from utils import lm

# Example answerability prompt from the code
ANSWERABILITY_PROMPT = """I would like you to judge question's answerability and answer the question.
I will provide a question and reference document, and you will judge whether the question is fully answerable based only on the reference document, i.e., whether the answer is included in the reference.
If yes, please reply with the answer only without any explanation or additional information.
If no, please reply with "unanswerable" only.

Reference document: {ref_document}

Question: {question}"""

# Test case
test_ref = "Paris is the capital and largest city of France. It has been one of the most important and influential cities globally for centuries."
test_question = "What is the capital of France?"

prompt = ANSWERABILITY_PROMPT.format(ref_document=test_ref, question=test_question)

print("=" * 80)
print("Testing Qwen3-32B answerability response...")
print("=" * 80)
print("\nPrompt:")
print(prompt)
print("\n" + "=" * 80)

# Generate with same parameters as in generate_question.py line 216
response = lm.generate(prompt, "Qwen/Qwen3-32B", temperature=0.3)

print("Response from Qwen:")
print(repr(response))
print("\n" + "=" * 80)
print(f"Response length in words: {len(response.split())}")
print(f"Response stripped: '{response.strip()}'")
print(f"Would pass 10-word check: {len(response.split()) <= 10}")
print(f"Contains 'unanswerable': {'unanswerable' in response.lower()}")
print("=" * 80)
