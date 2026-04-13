# ============================================================
# CONCEPT: Tool Response Inspection & tool_choice Options
# ============================================================
# WHAT: Deep-dives into the LLM's response structure when tools
#       are involved, and demonstrates the 3 tool_choice modes.
#
# RESPONSE STRUCTURE:
#   response.choices[0].message contains:
#     .content       → text the LLM said (may be empty if tool call)
#     .tool_calls    → list of tool calls the LLM wants to make
#     Each tool_call has:
#       .id              → unique ID (needed to match results back)
#       .function.name   → which tool to call
#       .function.arguments → JSON string of arguments
#   response.choices[0].finish_reason:
#     "tool_calls" → LLM wants to use a tool (not done yet)
#     "stop"       → LLM is done, .content has the final answer
#
# tool_choice OPTIONS:
#   "auto"     → LLM decides whether to use a tool or answer directly
#   "required" → LLM MUST call a tool (even if unnecessary)
#   {"type": "function", "function": {"name": "get_time"}}
#              → Force a SPECIFIC tool (ignores LLM's preference)
#
# ALSO SHOWS: Full conversation history with tool results,
#   demonstrating the complete message flow for multi-turn
#   tool-augmented conversations.
# ============================================================

from groq import Groq
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"


def get_weather(city):
    weather_db = {
        "London":    "Rainy, 12°C",
        "New York":  "Sunny, 22°C",
        "Tokyo":     "Humid, 28°C",
    }
    return weather_db.get(city, f"No data for {city}")

def get_time():
    from datetime import datetime
    return f"Current time: {datetime.now().strftime('%H:%M:%S')}"

def calculate(expression):
    try:
        return f"Result: {eval(expression)}"
    except:
        return "Could not calculate"


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city. Use when user asks about weather.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current time. Use when user asks what time it is.",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate a math expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression"}
                },
                "required": ["expression"]
            }
        }
    }
]


def run_tool(tool_name, tool_args):
    if tool_name == "get_weather":
        return get_weather(**tool_args)
    elif tool_name == "get_time":
        return get_time()
    elif tool_name == "calculate":
        return calculate(**tool_args)
    return "Unknown tool"


def inspect_response(response):
    msg = response.choices[0].message
    finish_reason = response.choices[0].finish_reason

    print(f"\n  finish_reason: '{finish_reason}'")

    if msg.content:
        print(f"  text part:     '{msg.content}'")

    if msg.tool_calls:
        for tc in msg.tool_calls:
            print(f"  tool_call_id:  '{tc.id}'")
            print(f"  tool name:     '{tc.function.name}'")
            print(f"  tool args:     {tc.function.arguments}")


def chat_with_tools(user_question, tool_choice="auto"):
    print(f"\n{'='*55}")
    print(f"USER: {user_question}")
    print(f"tool_choice: {tool_choice}")
    print(f"{'='*55}")

    messages = [{"role": "user", "content": user_question}]

    tool_choice_param = tool_choice
    if isinstance(tool_choice, dict):
        tool_choice_param = tool_choice

    while True:
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice_param
        )

        msg = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        print("\nINSPECTING RESPONSE:")
        inspect_response(response)

        if finish_reason == "tool_calls":
            print(f"\n  → finish_reason is 'tool_calls' = Claude wants to use a tool!")

            messages.append(msg)

            for tool_call in msg.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)

                print(f"\n  RUNNING: {tool_name}({tool_args})")
                result = run_tool(tool_name, tool_args)
                print(f"  RESULT:  {result}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)
                })

        else:
            print(f"\n  → finish_reason is '{finish_reason}' = Claude is giving final answer")
            print(f"\nCLAUDE: {msg.content}")
            return msg.content


print("\n" + "="*55)
print("DEMO 1: tool_choice='auto' — Claude decides")
print("="*55)

chat_with_tools("What is the weather in London?", tool_choice="auto")

chat_with_tools("What is the capital of France?", tool_choice="auto")


print("\n" + "="*55)
print("DEMO 2: tool_choice='required' — Claude MUST use a tool")
print("="*55)

chat_with_tools("Hello!", tool_choice="required")


print("\n" + "="*55)
print("DEMO 3: Force a SPECIFIC tool — always use get_time")
print("="*55)

chat_with_tools(
    "What's the weather in Tokyo?",
    tool_choice={"type": "function", "function": {"name": "get_time"}}
)


print("\n" + "="*55)
print("DEMO 4: Full conversation history — multi-turn with tools")
print("="*55)

messages = []

messages.append({"role": "user", "content": "What's the weather in New York?"})
print("\nConversation history BEFORE tool call:")
for m in messages:
    role = m["role"] if isinstance(m, dict) else "assistant"
    print(f"  [{role}]")

response = client.chat.completions.create(
    model=model_id,
    messages=messages,
    tools=tools,
    tool_choice="auto"
)

msg = response.choices[0].message
messages.append(msg)

for tc in msg.tool_calls:
    result = run_tool(tc.function.name, json.loads(tc.function.arguments))
    messages.append({
        "role": "tool",
        "tool_call_id": tc.id,
        "content": str(result)
    })

print("\nConversation history AFTER tool call:")
for i, m in enumerate(messages):
    if isinstance(m, dict):
        print(f"  [{i+1}] role={m['role']}")
    else:
        print(f"  [{i+1}] role=assistant (tool_calls)")

final = client.chat.completions.create(
    model=model_id,
    messages=messages,
    tools=tools
)
print(f"\nFINAL ANSWER: {final.choices[0].message.content}")
