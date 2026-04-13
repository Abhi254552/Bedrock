# ============================================================
# CONCEPT: Three Types of Graders for LLM Evaluation
# ============================================================
# WHAT: Implements three different ways to score LLM output,
#       upgrading the placeholder grader from pipeline.py.
#
# GRADER TYPES:
#   1. CODE GRADER (Deterministic / Rule-Based):
#      Pure Python logic — checks if output contains "def",
#      "return", ":", and length < 500 chars. Fast, free, but
#      can only verify mechanical/structural properties.
#
#   2. MODEL GRADER (LLM-as-Judge):
#      Uses ANOTHER LLM call to evaluate the quality of the
#      first LLM's output. Smart — can judge correctness,
#      style, edge cases. Costs API tokens. Uses prefill +
#      stop sequence to get clean JSON grading results.
#      KEY TRICK: Ask for strengths + weaknesses BEFORE score
#      to force the grader to think carefully.
#
#   3. HUMAN GRADER (Manual Review):
#      Prompts a human to read the output and enter a 1-10 score.
#      Most accurate but slowest. Used for final verification.
#
# WHY THIS MATTERS:
#   Production GenAI uses all 3: code graders for fast CI checks,
#   model graders for nuanced quality, human graders for auditing.
# ============================================================

from groq import Groq
from statistics import mean
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"

def add_user_message(messages, text):
    messages.append({"role": "user", "content": text})

def add_assistant_message(messages, text):
    messages.append({"role": "assistant", "content": text})

def chat(messages, stop_sequences=[]):
    response = client.chat.completions.create(
        model=model_id,
        messages=messages,
        stop=stop_sequences if stop_sequences else None
    )
    return response.choices[0].message.content

dataset = [
    {
        "task": "Write a Python function that adds two numbers",
        "expected_keyword": "def"
    },
    {
        "task": "Write a Python function that reverses a string",
        "expected_keyword": "def"
    },
    {
        "task": "Write a Python function that checks if a number is even",
        "expected_keyword": "def"
    }
]

def run_prompt(test_case):
    prompt = f"""
Please solve the following task:

{test_case["task"]}
"""
    messages = []
    add_user_message(messages, prompt)
    return chat(messages)

def code_grader(output, test_case):
    score = 0
    reasons = []

    # Check 1: Does it contain "def"? (is it actually a function?)
    if "def " in output:
        score += 4
        reasons.append(" Contains a function definition (def)")
    else:
        reasons.append(" Missing function definition (no def)")

    if ":" in output:
        score += 2
        reasons.append(" Contains colon (basic Python syntax)")
    else:
        reasons.append(" Missing colon")

    # Check 3: Does it contain "return"? (function returns something)
    if "return" in output:
        score += 2
        reasons.append(" Contains return statement")
    else:
        reasons.append("Missing return statement")

    # Check 4: Is it reasonably short? (not too verbose)
    if len(output) < 500:
        score += 2
        reasons.append(" Reasonably concise answer")
    else:
        reasons.append("Answer is quite long")

    return score, reasons   # returns score out of 10

def model_grader(test_case, output):
    eval_prompt = f"""
You are an expert Python code reviewer.

Task given to the AI:
{test_case["task"]}

AI's solution:
{output}

Evaluate this solution carefully. Provide your evaluation as JSON with:
- "strengths": array of 1-3 things done well
- "weaknesses": array of 1-3 things to improve
- "reasoning": one sentence summary
- "score": number from 1-10

Score guide:
  10 = Perfect, correct, clean code
  7  = Good but minor issues
  4  = Partially correct, significant issues
  1  = Wrong or completely off-task
"""
    messages = []
    add_user_message(messages, eval_prompt)
    add_assistant_message(messages, "```json")   # prefill for clean JSON

    eval_text = chat(messages, stop_sequences=["```"])

    try:
        result = json.loads(eval_text.strip())
        return result
    except json.JSONDecodeError:
        return {"score": 5, "reasoning": "Could not parse grader response",
                "strengths": [], "weaknesses": []}

def human_grader(test_case, output):
    print("\n" + "─" * 50)
    print("HUMAN GRADER — Please review this output:")
    print(f"Task:   {test_case['task']}")
    print(f"Output: {output[:200]}")
    print("─" * 50)

    while True:
        try:
            score = int(input("Enter score (1-10): "))
            if 1 <= score <= 10:
                reason = input("Why? (one sentence): ")
                return score, reason
        except ValueError:
            print("Please enter a number between 1 and 10")

def run_test_case(test_case):
    print(f"\nTesting: {test_case['task']}")

    # Step 1: Get Claude's answer
    output = run_prompt(test_case)
    print(f"Claude's answer (first 100 chars): {output[:100]}...")

    # Step 2a: Code grader (fast, free, mechanical checks)
    code_score, code_reasons = code_grader(output, test_case)
    print(f"\nCode Grader Score: {code_score}/10")
    for r in code_reasons:
        print(f"  {r}")

    # Step 2b: Model grader (smart, costs API call)
    model_grade = model_grader(test_case, output)
    print(f"\nModel Grader Score: {model_grade['score']}/10")
    print(f"  Reasoning: {model_grade['reasoning']}")
    print(f"  Strengths: {model_grade.get('strengths', [])}")
    print(f"  Weaknesses: {model_grade.get('weaknesses', [])}")

    # Use model grader score as the final score
    final_score = model_grade["score"]

    return {
        "task":        test_case["task"],
        "output":      output,
        "code_score":  code_score,
        "model_score": model_grade["score"],
        "reasoning":   model_grade["reasoning"],
        "final_score": final_score
    }

def run_eval(dataset):
    results = []

    for test_case in dataset:
        result = run_test_case(test_case)
        results.append(result)

    # Calculate average score
    average_score = mean([r["final_score"] for r in results])
    print(f"\n{'='*50}")
    print(f"FINAL AVERAGE SCORE: {average_score:.1f} / 10")
    print(f"{'='*50}")

    return results, average_score

print("=" * 50)
print("RUNNING EVALUATION PIPELINE")
print("=" * 50)

results, avg = run_eval(dataset)