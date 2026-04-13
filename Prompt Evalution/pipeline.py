# ============================================================
# CONCEPT: Evaluation Pipeline (Prompt Evaluation Folder Version)
# ============================================================
# WHAT: Same evaluation pipeline structure as Start/pipeline.py,
#       placed here in the Prompt Evaluation folder as the
#       foundational file for this module. Demonstrates the
#       dataset → prompt → grade → score pattern.
#
# NOTE: This version still uses a hardcoded score=10 placeholder.
#       The graders.py file in this same folder replaces it with
#       real code, model, and human graders.
#
# PIPELINE FLOW:
#   1. Define a dataset of test cases (question + expected answer)
#   2. For each test case: send to LLM, get output
#   3. Grade the output (placeholder here, real in graders.py)
#   4. Collect all scores, print results and average
#
# WHY DUPLICATE?
#   This folder focuses on evaluation techniques specifically.
#   The Start/ version introduces the concept; this version
#   is the starting point for deeper eval exploration.
# ============================================================

from groq import Groq
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"

def add_user_message(messages, text):
    messages.append({"role": "user", "content": text})

def chat(messages):
    response = client.chat.completions.create(
        model=model_id,
        messages=messages
    )
    return response.choices[0].message.content

dataset = [
    {
        "task": "What is 2+2?",
        "expected": "4"
    },
    {
        "task": "What is the capital of France?",
        "expected": "Paris"
    },
    {
        "task": "What color is the sky?",
        "expected": "blue"
    }
]

def run_prompt(test_case):
    prompt = f"""
Please solve the following task:

{test_case["task"]}
"""
    messages = []
    add_user_message(messages, prompt)
    output = chat(messages)
    return output

def run_test_case(test_case):
    output = run_prompt(test_case)

    score = 10

    return {
        "task":     test_case["task"],
        "expected": test_case["expected"],
        "output":   output,
        "score":    score
    }

def run_eval(dataset):
    results = []

    for i, test_case in enumerate(dataset):
        print(f"Running test {i+1}/{len(dataset)}: {test_case['task']}")
        result = run_test_case(test_case)
        results.append(result)

    return results

print("Starting evaluation pipeline...")
print("=" * 50)

results = run_eval(dataset)

print("\n" + "=" * 50)
print("RESULTS")
print("=" * 50)

for i, result in enumerate(results):
    print(f"\nTest {i+1}:")
    print(f"  Question:  {result['task']}")
    print(f"  Expected:  {result['expected']}")
    print(f"  Got:       {result['output'][:80]}...")   # first 80 chars
    print(f"  Score:     {result['score']}/10")

# Calculate average score
avg = sum(r["score"] for r in results) / len(results)
print(f"\n{'='*50}")
print(f"AVERAGE SCORE: {avg:.1f} / 10")
print(f"{'='*50}")

# Also print full results as JSON (so you can see the structure)
print("\nFULL RESULTS AS JSON:")
print(json.dumps(results, indent=2))