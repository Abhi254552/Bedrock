# ============================================================
# CONCEPT: Tool Response Structure & Conversation Flow
# ============================================================
# WHAT: A deep-dive into the exact data structures exchanged
#       between your code and the LLM during tool use.
#       Shows every message in the conversation history and
#       explains what each field means.
#
# KEY STRUCTURES:
#   chat() returns (text, finish_reason, full_msg):
#     text          → the text the LLM said (empty during tool calls)
#     finish_reason → "stop" (done) or "tool_calls" (wants a tool)
#     full_msg      → complete message object for conversation history
#
# CONVERSATION HISTORY (5 steps):
#   [0] user:      "What's the weather in Tokyo?"
#   [1] assistant:  {tool_calls: [{name: "get_weather", args: {city: "Tokyo"}}]}
#   [2] tool:       {tool_call_id: "xxx", content: "Humid, 28°C"}
#   [3] assistant:  "The weather in Tokyo is Humid at 28°C"
#
# ALSO DEMONSTRATES:
#   - tool_choice="auto"     → LLM decides
#   - tool_choice="required" → LLM must use a tool
#   - tool_choice={specific} → force a particular tool
# ============================================================

from groq import Groq
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"


def get_weather(city):
    data = {
        "London":   "Rainy, 12°C",
        "New York": "Sunny, 22°C",
        "Tokyo":    "Humid, 28°C",
    }
    return data.get(city, f"No data for {city}")

def get_time():
    from datetime import datetime
    return datetime.now().strftime("%H:%M:%S")


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current time.",
            "parameters": {"type": "object", "properties": {}}
        }
    }
]


def add_user_message(messages, content):
    """
    Handles both plain text and complex content (list of parts).
    Plain text:    add_user_message(messages, "Hello")
    Complex content: add_user_message(messages, [{"toolResult": {...}}])
    """
    if isinstance(content, str):
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": content})

def add_assistant_message(messages, content):
    """
    Handles both plain text and the full message object from Claude.
    """
    if isinstance(content, str):
        messages.append({"role": "assistant", "content": content})
    else:
        messages.append(content)


def chat(messages, tools=None, tool_choice="auto"):
    """
    Returns: (text, finish_reason, full_message)
    text          → the text Claude said (may be empty if only tool call)
    finish_reason → "stop" or "tool_calls"
    full_message  → the complete message object (needed for conversation history)
    """
    params = {
        "model": model_id,
        "messages": messages,
    }
    if tools:
        params["tools"] = tools
        params["tool_choice"] = tool_choice

    response = client.chat.completions.create(**params)

    msg = response.choices[0].message
    finish_reason = response.choices[0].finish_reason
    text = msg.content or ""

    return text, finish_reason, msg


def run_tool(tool_name, tool_args):
    print(f"    Running: {tool_name}({tool_args})")
    if tool_name == "get_weather":
        return get_weather(**tool_args)
    elif tool_name == "get_time":
        return get_time()
    return "Unknown tool"


print("=" * 55)
print("DEMO 1: Inspect the full response structure")
print("=" * 55)

messages = []
add_user_message(messages, "What is the weather in London?")

text, finish_reason, full_msg = chat(messages, tools=tools)

print(f"\nfinish_reason:  '{finish_reason}'")
print(f"text part:      '{text}'")
print(f"has tool_calls: {full_msg.tool_calls is not None}")

if full_msg.tool_calls:
    for tc in full_msg.tool_calls:
        print(f"\n  tool_call_id: '{tc.id}'")
        print(f"  name:         '{tc.function.name}'")
        print(f"  arguments:    {tc.function.arguments}")

        args = json.loads(tc.function.arguments)
        print(f"  parsed args:  {args}")


print("\n" + "=" * 55)
print("DEMO 2: The complete conversation flow")
print("Showing FULL message history at each step")
print("=" * 55)

messages = []

print("\nSTEP 1 — User asks question")
add_user_message(messages, "What's the weather in Tokyo?")
print(f"  messages count: {len(messages)}")
print(f"  messages[0]: role={messages[0]['role']}, content='{messages[0]['content']}'")

print("\nSTEP 2 — Send to Claude, get tool request back")
text, finish_reason, full_msg = chat(messages, tools=tools)
print(f"  finish_reason: '{finish_reason}'")
print(f"  text: '{text}'")
print(f"  tool requested: {full_msg.tool_calls[0].function.name if full_msg.tool_calls else 'None'}")

print("\nSTEP 3 — Add Claude's response to history")
add_assistant_message(messages, full_msg)
print(f"  messages count: {len(messages)}")
print(f"  messages[1]: role=assistant (with tool_calls)")

print("\nSTEP 4 — Run the tool, add result to history")
for tc in full_msg.tool_calls:
    tool_name = tc.function.name
    tool_args = json.loads(tc.function.arguments)
    result = run_tool(tool_name, tool_args)

    messages.append({
        "role": "tool",
        "tool_call_id": tc.id,
        "content": str(result)
    })

print(f"  messages count: {len(messages)}")
print(f"  messages[2]: role=tool, content='{messages[2]['content']}'")

print("\nSTEP 5 — Send full history back to Claude for final answer")
text, finish_reason, final_msg = chat(messages, tools=tools)
print(f"  finish_reason: '{finish_reason}'")
print(f"\nFINAL ANSWER: {text}")


print("\n" + "=" * 55)
print("DEMO 3: Tool choice options")
print("=" * 55)

print("\nauto — Claude decides (question has no tool needed):")
messages = []
add_user_message(messages, "What is 2+2?")
text, finish_reason, msg = chat(messages, tools=tools, tool_choice="auto")
print(f"  finish_reason: {finish_reason}")
print(f"  answer: {text[:80]}")

print("\nrequired — Claude MUST use a tool (even for 2+2!):")
messages = []
add_user_message(messages, "What is 2+2?")
text, finish_reason, msg = chat(messages, tools=tools, tool_choice="required")
print(f"  finish_reason: {finish_reason}")
if msg.tool_calls:
    print(f"  forced to call: {msg.tool_calls[0].function.name}")

print("\nspecific — Force get_time even though user asked about weather:")
messages = []
add_user_message(messages, "What's the weather in London?")
text, finish_reason, msg = chat(
    messages,
    tools=tools,
    tool_choice={"type": "function", "function": {"name": "get_time"}}
)
print(f"  finish_reason: {finish_reason}")
if msg.tool_calls:
    print(f"  forced to call: {msg.tool_calls[0].function.name} (ignored weather request!)")
