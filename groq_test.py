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