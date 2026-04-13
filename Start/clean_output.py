# ============================================================
# CONCEPT: Clean Output Extraction (Prefill + Stop Combined)
# ============================================================
# WHAT: Practical application of prefill + stop sequences to
#       extract ONLY the desired content — no markdown wrappers,
#       no explanatory text, no "Here is the JSON:" preamble.
#
# TECHNIQUE:
#   1. Prefill assistant with "```json" → model starts writing JSON
#   2. Set stop sequence to "```"       → model stops at closing fence
#   3. Result: pure JSON string, ready to parse with json.loads()
#
# DEMOS:
#   - Extract clean JSON (EventBridge rule)
#   - Extract clean Python code (no markdown)
#   - Extract clean bulleted list (no intro text)
#
# WHY THIS MATTERS:
#   When building pipelines, you need PARSEABLE output.
#   LLMs love to add "Sure! Here's the code:" before the code.
#   This technique eliminates all that noise automatically.
#   It's the standard pattern used in production GenAI apps.
# ============================================================

from groq import Groq
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"

def add_user_message(messages, text):
    messages.append({"role": "user", "content": text})

def add_assistant_message(messages, text):
    messages.append({"role": "assistant", "content": text})

def chat(messages, system=None, temperature=1.0, stop_sequences=[]):
    all_messages = []
    if system:
        all_messages.append({"role": "system", "content": system})
    all_messages += messages

    response = client.chat.completions.create(
        model=model_id,
        messages=all_messages,
        temperature=temperature,
        stop=stop_sequences if stop_sequences else None
    )
    return response.choices[0].message.content

print("=" * 50)
print("DEMO 1: WITHOUT technique (messy)")
print("=" * 50)

messages = []
add_user_message(messages, "Give me a short AWS EventBridge rule as JSON.")
answer = chat(messages)
print(answer)

print("\n" + "=" * 50)
print("DEMO 2: WITH technique (clean JSON only)")
print("=" * 50)

messages = []
add_user_message(messages, "Give me a short AWS EventBridge rule as JSON.")

add_assistant_message(messages, "```json")

text = chat(messages, stop_sequences=["```"])
print("Raw result:")
print(repr(text))

clean_json = text.strip()
print("\nCleaned result:")
print(clean_json)

try:
    parsed = json.loads(clean_json)
    print("\nParsed as Python dictionary:")
    print(json.dumps(parsed, indent=2))
except json.JSONDecodeError:
    print("Not valid JSON — try again")

print("\n" + "=" * 50)
print("DEMO 3: Clean Python code only")
print("=" * 50)

messages = []
add_user_message(messages, "Write a Python function that adds two numbers.")
add_assistant_message(messages, "```python")
code = chat(messages, stop_sequences=["```"])

print(code.strip())

print("\n" + "=" * 50)
print("DEMO 4: Clean bulleted list only")
print("=" * 50)

messages = []
add_user_message(messages, "List 3 benefits of AWS Lambda.")
add_assistant_message(messages, "-")
bullet_list = chat(messages, stop_sequences=["\n\n"])

print("-" + bullet_list.strip())
