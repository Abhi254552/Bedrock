# ============================================================
# CONCEPT: AWS Bedrock Streaming — converse() vs converse_stream()
# ============================================================
# WHAT: Same streaming concept as groq_test.py but using the
#       AWS Bedrock SDK (boto3) instead of Groq.
#       Shows the Bedrock-specific API format for both
#       non-streaming and streaming responses.
#
# KEY DIFFERENCES FROM GROQ:
#   - Uses boto3.client("bedrock-runtime") instead of Groq()
#   - Messages use {"text": "..."} instead of plain strings
#   - Non-streaming: client.converse(modelId=..., messages=...)
#   - Streaming:     client.converse_stream(modelId=..., messages=...)
#   - Stream events:  response["stream"] → "contentBlockDelta" events
#
# WHY THIS MATTERS:
#   In production GenAI on AWS, you use Bedrock (not Groq).
#   The concepts are identical — only the API shape differs.
#   This file bridges the gap between learning (Groq) and
#   production (Bedrock).
# ============================================================

import boto3
import os

client = boto3.client(
    "bedrock-runtime",
    region_name="us-east-1",
    aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY")
)

model_id = "anthropic.claude-3-haiku-20240307-v1:0"

messages = [
    {
        "role": "user",
        "content": [{"text": "Write a 3 sentence story about a robot."}]
    }
]

print("WITHOUT STREAMING:")
response = client.converse(modelId=model_id, messages=messages)
print(response["output"]["message"]["content"][0]["text"])

print()
print("-" * 40)
print()

print("WITH STREAMING:")
response = client.converse_stream(modelId=model_id, messages=messages)

for event in response["stream"]:
    if "contentBlockDelta" in event:
        chunk = event["contentBlockDelta"]["delta"]["text"]
        print(chunk, end="", flush=True)

print()