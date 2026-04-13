# ============================================================
# CONCEPT: LLM Client Setup & Basic Chat Completion
# ============================================================
# WHAT: Sets up a connection to the Groq API (LLM provider)
#       and sends a simple question to the Llama 3.3 model.
#       Demonstrates the foundational "chat completion" pattern
#       used across ALL LLM applications.
#
# KEY IDEAS:
#   - API Client:  The Groq() object handles authentication
#                  and HTTP requests to the LLM service.
#   - Messages:    Conversations are a list of dicts with
#                  "role" (user/assistant) and "content".
#   - Chat Helper: A reusable function that wraps the API call,
#                  supports system prompts and temperature control.
#   - Temperature: Controls randomness (0 = deterministic,
#                  1 = creative, 2 = very random).
#
# FLOW:
#   1. Create API client with key
#   2. Build a messages list (conversation history)
#   3. Send to model via chat.completions.create()
#   4. Extract response text from response.choices[0]
#
# THIS IS THE FOUNDATION for every file that follows.
# ============================================================

from groq import Groq
import os

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY")
)

model_id = "llama-3.3-70b-versatile"

def add_user_message(messages, text):
    messages.append({
        "role": "user",
        "content": text
    })

def add_assistant_message(messages, text):
    messages.append({
        "role": "assistant",
        "content": text
    })

def chat(messages, system=None, temperature=1.0):
    all_messages = []

    if system:
        all_messages.append({"role": "system", "content": system})

    all_messages += messages

    response = client.chat.completions.create(
        model=model_id,
        messages=all_messages,
        temperature=temperature
    )
    return response.choices[0].message.content

messages = []

add_user_message(messages, "What is AWS Bedrock and what can I build with it?")

answer = chat(messages)

print("AI says:")
print(answer)