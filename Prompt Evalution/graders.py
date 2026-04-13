# ============================================================
# CONCEPT: Graders Deep Dive — Code, Model, and Human Graders
# ============================================================
# WHAT: A detailed, annotated version of the 3 grader types
#       (same logic as Start/graders.py but with richer comments
#       explaining WHEN and WHY to use each grader type).
#
# GRADER COMPARISON:
#   ┌──────────────┬──────────────┬──────────────┬──────────────┐
#   │              │ Code Grader  │ Model Grader │ Human Grader │
#   ├──────────────┼──────────────┼──────────────┼──────────────┤
#   │ Speed        │ Instant      │ ~1 sec       │ Minutes      │
#   │ Cost         │ Free         │ API tokens   │ Human time   │
#   │ Intelligence │ Low          │ High         │ Highest      │
#   │ Use in CI    │ Yes          │ Yes          │ No           │
#   │ Best for     │ Format/syntax│ Quality/logic│ Final audit  │
#   └──────────────┴──────────────┴──────────────┴──────────────┘
#
# KEY TECHNIQUE (Model Grader):
#   Ask for strengths + weaknesses + reasoning BEFORE the score.
#   This prevents the model from defaulting to a lazy "6/10".
#   Prefill with "```json" + stop at "```" for clean JSON output.
#
# FULL EVAL PIPELINE:
#   For each test case:
#     1. Get LLM output (run_prompt)
#     2. Code grader scores it (fast, mechanical checks)
#     3. Model grader scores it (smart, quality checks)
#     4. Combine into final score
#   Then: average all final scores across the dataset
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

# ============================================================
# GRADER TYPE 1: CODE GRADER
# ============================================================
# Uses pure Python logic — no API call needed.
# Fast and free but can only check simple/mechanical things.
#
# Good for:
#   ✅ Does the answer contain "def"?      (is it Python?)
#   ✅ Is the answer less than 500 chars?  (is it short?)
#   ✅ Does it NOT contain "import os"?    (security check)
#   ❌ Is the code good quality?           (too complex for code)
#   ❌ Does it solve the task correctly?   (too complex for code)

def code_grader(output, test_case):
    score = 0
    reasons = []

    # Check 1: Does it contain "def"? (is it actually a function?)
    if "def " in output:
        score += 4
        reasons.append("✅ Contains a function definition (def)")
    else:
        reasons.append("❌ Missing function definition (no def)")

    # Check 2: Does it contain a colon? (basic Python syntax)
    if ":" in output:
        score += 2
        reasons.append("✅ Contains colon (basic Python syntax)")
    else:
        reasons.append("❌ Missing colon")

    # Check 3: Does it contain "return"? (function returns something)
    if "return" in output:
        score += 2
        reasons.append("✅ Contains return statement")
    else:
        reasons.append("❌ Missing return statement")

    # Check 4: Is it reasonably short? (not too verbose)
    if len(output) < 500:
        score += 2
        reasons.append("✅ Reasonably concise answer")
    else:
        reasons.append("⚠️ Answer is quite long")

    return score, reasons   # returns score out of 10

# ============================================================
# GRADER TYPE 2: MODEL GRADER
# ============================================================
# Uses another AI call to evaluate quality.
# More expensive (costs API tokens) but much smarter.
#
# Good for:
#   ✅ Is the code correct and complete?
#   ✅ Does it actually solve the task?
#   ✅ Is it good quality code?
#   ✅ Any edge cases handled?
#
# KEY INSIGHT: Ask for strengths + weaknesses + reasoning
# BEFORE the score. This forces the grader to think carefully
# instead of just defaulting to a middling score like 6.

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

# ============================================================
# GRADER TYPE 3: HUMAN GRADER
# ============================================================
# YOU manually read and score the output.
# Most accurate but slow — used for final verification.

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

# ============================================================
# RUN TEST CASE — using all 3 graders
# ============================================================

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

# ============================================================
# RUN THE FULL EVALUATION
# ============================================================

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