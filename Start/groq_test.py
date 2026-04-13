# ============================================================
# CONCEPT: Streaming vs Non-Streaming LLM Responses
# ============================================================
# WHAT: Demonstrates two ways to receive LLM output:
#       1. NON-STREAMING — Wait for the entire response, then
#          print it all at once. Simple but slow for the user.
#       2. STREAMING — Receive tokens as they are generated,
#          printing them in real-time (like ChatGPT typing).
#
# KEY IDEAS:
#   - stream=True:   Returns a generator of small "chunks"
#                    instead of one big response object.
#   - chunk.choices[0].delta.content: Each chunk has a small
#                    piece of text (a few tokens).
#   - flush=True:    Forces Python to print immediately,
#                    not wait for a full line buffer.
#
# WHY STREAMING MATTERS:
#   - Better UX: User sees text appearing instantly
#   - Lower perceived latency: First token arrives in ~100ms
#   - Required for chatbots, real-time apps, long answers
#
# WHEN TO USE EACH:
#   Non-streaming: Backend pipelines, batch processing, evals
#   Streaming:     Chat UIs, real-time apps, user-facing tools
# ============================================================

from groq import Groq
import os

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY")
)

model_id = "llama-3.3-70b-versatile"

print("WITHOUT STREAMING:")

response = client.chat.completions.create(
    model=model_id,
    messages=[
        {"role": "user", "content": "Write a 3 sentence story about a robot."}
    ]
)

print(response.choices[0].message.content)

print()
print("-" * 40)
print()

print("WITH STREAMING:")

response = client.chat.completions.create(
    model=model_id,
    messages=[
        {"role": "user", "content": "Write a 3 sentence story about a robot."}
    ],
    stream=True
)

for chunk in response:
    text = chunk.choices[0].delta.content
    if text:
        print(text, end="", flush=True)

print()