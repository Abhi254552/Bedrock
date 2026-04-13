# ============================================================
# CONCEPT: Prompt Engineering — Iterative Prompt Improvement
# ============================================================
# WHAT: Demonstrates the CORE skill of prompt engineering:
#       writing multiple versions of a prompt, evaluating each
#       with a grader, and comparing scores to find the best one.
#
# THE 3 PROMPT VERSIONS:
#   V1 (Naive):  "What should this person eat?" — vague, no
#                structure, no requirements. Expected: low score.
#   V2 (Specific): Adds explicit requirements — calories, macros,
#                  4 meals, portions, timing. Expected: medium score.
#   V3 (Role+Format): Adds a ROLE ("sports nutritionist"), strict
#                     output FORMAT, and restriction emphasis.
#                     Expected: high score.
#
# KEY LESSONS:
#   1. Be SPECIFIC — tell the model exactly what to include
#   2. Assign a ROLE — models perform better with expertise context
#   3. Define FORMAT — structured output is more useful and consistent
#   4. Emphasize CONSTRAINTS — "IMPORTANT: respect restrictions"
#   5. MEASURE everything — use eval pipeline to compare versions
#
# PIPELINE:
#   For each prompt version:
#     Run all 3 test cases → Grade each output → Average score
#   Then compare: V1 avg vs V2 avg vs V3 avg
#
# THIS IS HOW PRODUCTION PROMPT ENGINEERING WORKS:
#   Write prompt → Eval → Iterate → Eval → Ship best version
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
        "height": "180 cm",
        "weight": "80 kg",
        "goal": "Build muscle mass",
        "restrictions": "No pork"
    },
    {
        "height": "165 cm",
        "weight": "60 kg",
        "goal": "Lose weight and improve endurance",
        "restrictions": "Vegan"
    },
    {
        "height": "175 cm",
        "weight": "70 kg",
        "goal": "Maintain weight and improve performance",
        "restrictions": "Gluten-free"
    }
]

def grade_output(prompt_inputs, output):
    grader_prompt = f"""
You are a professional sports nutritionist and evaluator.

Athlete profile:
- Height: {prompt_inputs["height"]}
- Weight: {prompt_inputs["weight"]}
- Goal: {prompt_inputs["goal"]}
- Dietary restrictions: {prompt_inputs["restrictions"]}

Meal plan generated:
{output}

Evaluate this meal plan. Provide JSON with:
- "strengths": array of 1-3 things done well
- "weaknesses": array of 1-3 things missing or wrong
- "reasoning": one sentence summary
- "score": number 1-10

Score guide:
  10 = Perfect: has calories, macros, exact foods, portions, timing, respects restrictions
  7  = Good but missing 1-2 important elements
  4  = Basic answer, missing most details
  1  = Completely wrong or ignores restrictions
"""
    messages = []
    add_user_message(messages, grader_prompt)
    add_assistant_message(messages, "```json")

    result_text = chat(messages, stop_sequences=["```"])
    try:
        return json.loads(result_text.strip())
    except:
        return {"score": 5, "reasoning": "Parse error", "strengths": [], "weaknesses": []}

# ============================================================
# STEP 3: THE EVALUATION RUNNER
# ============================================================

def run_evaluation(run_prompt_function, dataset, version_name):
    print(f"\n{'='*55}")
    print(f"EVALUATING: {version_name}")
    print(f"{'='*55}")

    all_scores = []

    for i, test_case in enumerate(dataset):
        print(f"\nTest {i+1}: {test_case['goal']} ({test_case['restrictions']})")

        # Get meal plan from our prompt
        output = run_prompt_function(test_case)

        # Grade the output
        grade = grade_output(test_case, output)
        score = grade["score"]
        all_scores.append(score)

        print(f"Score:     {score}/10")
        print(f"Reasoning: {grade['reasoning']}")
        print(f"Strengths: {grade.get('strengths', [])}")
        print(f"Weaknesses:{grade.get('weaknesses', [])}")
        print(f"Output preview: {output[:150]}...")

    avg = mean(all_scores)
    print(f"\n{'─'*55}")
    print(f"SCORES:  {all_scores}")
    print(f"AVERAGE: {avg:.2f} / 10  ← {version_name}")
    print(f"{'─'*55}")
    return avg

# ============================================================
# PROMPT V1: NAIVE / BAD PROMPT
# ============================================================
# Very simple — just asks "what should this person eat?"
# No formatting, no specific requirements, no structure.
# Expected score: very low (2-4 out of 10)

def run_prompt_v1(prompt_inputs):
    prompt = f"""
What should this person eat?

- Height: {prompt_inputs["height"]}
- Weight: {prompt_inputs["weight"]}
- Goal: {prompt_inputs["goal"]}
- Dietary restrictions: {prompt_inputs["restrictions"]}
"""
    messages = []
    add_user_message(messages, prompt)
    return chat(messages)

# ============================================================
# PROMPT V2: ADD SPECIFIC REQUIREMENTS
# ============================================================
# We tell Claude EXACTLY what we want in the output.
# More specific = better results.
# Expected score: medium (5-7 out of 10)

def run_prompt_v2(prompt_inputs):
    prompt = f"""
Create a 1-day meal plan for this athlete.

Athlete profile:
- Height: {prompt_inputs["height"]}
- Weight: {prompt_inputs["weight"]}
- Goal: {prompt_inputs["goal"]}
- Dietary restrictions: {prompt_inputs["restrictions"]}

The meal plan MUST include:
- Total daily calories
- Macronutrient breakdown (protein, carbs, fats in grams)
- 4 meals: breakfast, lunch, dinner, snack
- Each meal must list exact foods and portion sizes
- Meal timing recommendations
"""
    messages = []
    add_user_message(messages, prompt)
    return chat(messages)

# ============================================================
# PROMPT V3: ADD FORMAT + ROLE + RESTRICTIONS CHECK
# ============================================================
# Add a role (sports nutritionist), strict format,
# and explicit instruction to respect dietary restrictions.
# Expected score: high (8-10 out of 10)

def run_prompt_v3(prompt_inputs):
    prompt = f"""
You are a professional sports nutritionist.
Create a compact, precise 1-day meal plan for this athlete.

Athlete profile:
- Height: {prompt_inputs["height"]}
- Weight: {prompt_inputs["weight"]}
- Goal: {prompt_inputs["goal"]}
- Dietary restrictions: {prompt_inputs["restrictions"]}

IMPORTANT: Strictly respect all dietary restrictions.

Use this exact format:

DAILY TOTALS
Calories: [number] kcal
Protein: [number]g | Carbs: [number]g | Fats: [number]g

BREAKFAST ([time])
- [food item]: [portion]
- [food item]: [portion]

LUNCH ([time])
- [food item]: [portion]
- [food item]: [portion]

SNACK ([time])
- [food item]: [portion]

DINNER ([time])
- [food item]: [portion]
- [food item]: [portion]
"""
    messages = []
    add_user_message(messages, prompt)
    return chat(messages)

# ============================================================
# RUN ALL 3 VERSIONS AND COMPARE
# ============================================================

score_v1 = run_evaluation(run_prompt_v1, dataset, "V1 - Naive prompt")
score_v2 = run_evaluation(run_prompt_v2, dataset, "V2 - With requirements")
score_v3 = run_evaluation(run_prompt_v3, dataset, "V3 - With role + format")

# Final comparison
print(f"\n{'='*55}")
print("FINAL COMPARISON — Prompt Improvement Journey")
print(f"{'='*55}")
print(f"V1 (naive):              {score_v1:.2f} / 10  ← starting point")
print(f"V2 (with requirements):  {score_v2:.2f} / 10  ← improved")
print(f"V3 (role + format):      {score_v3:.2f} / 10  ← best version")
print()
print(f"Total improvement: +{score_v3 - score_v1:.2f} points")
print()

if score_v3 >= 8:
    print("✅ V3 is ready to ship! Score is 8 or above.")
else:
    print("⚠️  V3 needs more work. Keep iterating!")