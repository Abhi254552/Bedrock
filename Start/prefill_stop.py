# ============================================================
# CONCEPT: Prefilled Assistant Messages & Stop Sequences
# ============================================================
# WHAT: Two powerful techniques to control LLM output format:
#
# 1. PREFILLED ASSISTANT MESSAGES:
#    Add a partial assistant message BEFORE calling the API.
#    The model continues from where you left off, steering its
#    response in the direction you want.
#    Example: Prefill with '{"name": "Python", "' forces JSON output.
#    Example: Prefill with "Coffee is better because" forces that opinion.
#
# 2. STOP SEQUENCES:
#    Tell the model to STOP generating when it hits a specific string.
#    Example: stop=["```"] makes the model stop at the closing code fence.
#    Example: stop=["."] makes the model stop after the first sentence.
#
# WHY THESE MATTER:
#   - Force specific output formats (JSON, code, lists)
#   - Control response length precisely
#   - Steer the model's opinion or direction
#   - Extract clean, parseable output without extra commentary
#
# COMBINED POWER:
#   Prefill with "```json" + stop at "```" = pure JSON, no markdown.
#   This is the most reliable way to get structured output.
# ============================================================

from groq import Groq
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
print("PART 1: PREFILLED ASSISTANT MESSAGES")
print("=" * 50)

print("\nNo prefill — Claude answers freely:")
messages = []
add_user_message(messages, "Is coffee or tea better for breakfast?")
answer = chat(messages)
print(answer)

print("\nPrefill with 'Coffee is better because':")
messages = []
add_user_message(messages, "Is coffee or tea better for breakfast?")
add_assistant_message(messages, "Coffee is better because")
answer = chat(messages)
print("Coffee is better because" + answer)

print("\nPrefill with 'Tea is better because':")
messages = []
add_user_message(messages, "Is coffee or tea better for breakfast?")
add_assistant_message(messages, "Tea is better because")
answer = chat(messages)
print("Tea is better because" + answer)

print("\nPrefill to force JSON format:")
messages = []
add_user_message(messages, "Give me info about Python programming language.")
add_assistant_message(messages, '{"name": "Python", "')
answer = chat(messages)
print('{"name": "Python", "' + answer)

print("\n" + "=" * 50)
print("PART 2: STOP SEQUENCES")
print("=" * 50)

print("\nNo stop sequence — counts to 10:")
messages = []
add_user_message(messages, "Count from 1 to 10, just the numbers separated by commas.")
answer = chat(messages)
print(answer)

print("\nStop sequence = ['5'] — stops before 5:")
messages = []
add_user_message(messages, "Count from 1 to 10, just the numbers separated by commas.")
answer = chat(messages, stop_sequences=["5"])
print(answer)

print("\nStop sequence = ['3'] — stops even earlier:")
messages = []
add_user_message(messages, "Count from 1 to 10, just the numbers separated by commas.")
answer = chat(messages, stop_sequences=["3"])
print(answer)

print("\nMultiple stop sequences = ['5', '7'] — stops at first match:")
messages = []
add_user_message(messages, "Count from 1 to 10, just the numbers separated by commas.")
answer = chat(messages, stop_sequences=["5", "7"])
print(answer)

print("\nStop after first sentence using '.' as stop sequence:")
messages = []
add_user_message(messages, "Tell me about AWS in detail.")
answer = chat(messages, stop_sequences=["."])
print(answer)