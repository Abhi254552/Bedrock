# ============================================================
# CONCEPT: Evaluation Pipeline — Testing LLM Output Quality
# ============================================================
# WHAT: A basic framework for systematically testing how well
#       an LLM answers questions. This is the FOUNDATION of
#       prompt engineering — you can't improve what you can't measure.
#
# KEY IDEAS:
#   - Dataset:    A list of test cases, each with a task and
#                 expected answer.
#   - run_prompt: Sends one test case to the LLM and gets output.
#   - run_test_case: Runs the prompt + grades the output.
#   - run_eval:   Loops through ALL test cases, collects scores,
#                 and calculates the average.
#
# PIPELINE FLOW:
#   Dataset → run_prompt() → LLM Output → Grade → Score → Average
#
# NOTE: The grader here is hardcoded to score=10 (placeholder).
#       The next file (graders.py) replaces this with real graders.
#
# WHY THIS MATTERS:
#   Every production GenAI system needs an eval pipeline.
#   Without it, you're guessing whether your prompts are good.
#   This pattern (dataset + prompt + grader) is industry standard.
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
    # Send to Claude
    messages = []
    add_user_message(messages, prompt)
    output = chat(messages)
    return output

def run_test_case(test_case):
    # Step 1: Get Claude's answer
    output = run_prompt(test_case)

    # Step 2: Grade the answer
    # TODO: Replace with real grader in next lesson

    score = 10

    # Step 3: Return everything packaged together
    return {
        "task":     test_case["task"],      # the original question
        "expected": test_case["expected"],  # what correct answer looks like
        "output":   output,                 # what Claude actually said
        "score":    score                   # grade (hardcoded for now)
    }

def run_eval(dataset):
    results = []

    for i, test_case in enumerate(dataset):
        print(f"Running test {i+1}/{len(dataset)}: {test_case['task']}")
        result = run_test_case(test_case)
        results.append(result)

    return results

# ============================================================
# 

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