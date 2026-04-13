# ============================================================
# CONCEPT: The Agentic Conversation Loop (While True Pattern)
# ============================================================
# WHAT: Implements the core "agentic loop" — the while-True
#       pattern that keeps calling the LLM until it's done.
#       This is the HEART of every AI agent.
#
# THE LOOP:
#   while True:
#     1. Send messages to LLM
#     2. Check finish_reason:
#        - "tool_calls" → run tools, add results, loop again
#        - "stop"       → break, show final answer
#
# WHY A LOOP?
#   Some questions need multiple tool calls in sequence:
#     User: "What's the weather in Tokyo and what time is it?"
#     Iteration 1: LLM calls get_weather + get_time (2 tools)
#     Iteration 2: LLM writes final answer using both results
#
#   Simple questions need just 1 iteration:
#     User: "What is 1+1?"
#     Iteration 1: LLM answers directly (no tools needed)
#
# THIS PATTERN IS THE FOUNDATION OF:
#   - Bedrock Agents (orchestration loop)
#   - LangChain Agents (agent executor)
#   - AutoGPT, CrewAI, any AI agent framework
#   - Cursor / Copilot (tool loop for code editing)
# ============================================================

from groq import Groq
from datetime import datetime
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"


def get_current_datetime():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_weather(city):
    data = {
        "London":   "Rainy, 12°C",
        "New York": "Sunny, 22°C",
        "Tokyo":    "Humid, 28°C",
    }
    return data.get(city, f"No data for {city}")


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current date and time. Use when user asks what time or date it is.",
            "parameters": {"type": "object", "properties": {}}
        }
    },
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
    }
]


def run_single_tool(tool_name, tool_args):
    if tool_name == "get_current_datetime":
        return get_current_datetime()
    elif tool_name == "get_weather":
        return get_weather(**tool_args)
    else:
        raise Exception(f"Unknown tool: {tool_name}")


def chat(messages, tools=None):
    """
    Sends messages to Claude.
    Returns a dict with:
      text        → what Claude said
      stop_reason → why Claude stopped ("tool_calls" or "stop")
      full_msg    → the complete message object (needed for history)
      tool_calls  → list of tool calls (empty if none)
    """
    params = {"model": model_id, "messages": messages}
    if tools:
        params["tools"] = tools
        params["tool_choice"] = "auto"

    response = client.chat.completions.create(**params)

    msg         = response.choices[0].message
    stop_reason = response.choices[0].finish_reason
    text        = msg.content or ""
    tool_calls  = msg.tool_calls or []

    return {
        "text":        text,
        "stop_reason": stop_reason,
        "full_msg":    msg,
        "tool_calls":  tool_calls
    }


def run_tools(tool_calls):
    """
    Runs ALL tools Claude requested.
    Returns list of tool result messages.
    """
    results = []
    for tc in tool_calls:
        tool_name = tc.function.name
        tool_args = json.loads(tc.function.arguments)

        try:
            output = run_single_tool(tool_name, tool_args)
            results.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      str(output)
            })
            print(f"    ✅ {tool_name}({tool_args}) → {output}")
        except Exception as e:
            results.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      f"Error: {e}"
            })
            print(f"    ❌ {tool_name} failed: {e}")

    return results


def run_conversation(user_question):
    """
    The main conversation loop.
    Handles BOTH tool-requiring and simple questions automatically.

    LOOP:
      1. Ask Claude
      2. Save response to history
      3. If stop_reason = tool_calls → run tools, add results, loop again
      4. If stop_reason = stop       → show answer, break
    """
    print(f"\n{'='*55}")
    print(f"USER: {user_question}")
    print(f"{'='*55}")

    messages = [{"role": "user", "content": user_question}]
    iteration = 0

    while True:
        iteration += 1
        print(f"\n[Loop iteration {iteration}]")

        result = chat(messages, tools=tools)

        print(f"  stop_reason: '{result['stop_reason']}'")
        if result["text"]:
            print(f"  text: '{result['text'][:80]}'")
        if result["tool_calls"]:
            print(f"  tool_calls: {[tc.function.name for tc in result['tool_calls']]}")

        messages.append(result["full_msg"])

        if result["stop_reason"] == "tool_calls":
            print(f"\n  → Tool use detected! Running tools...")
            tool_results = run_tools(result["tool_calls"])

            for tr in tool_results:
                messages.append(tr)

            print(f"  → Tools done. Looping back to ask Claude again...")

        else:
            print(f"\n  → stop_reason is '{result['stop_reason']}' → Done!")
            break

    print(f"\nFINAL ANSWER: {result['text']}")
    print(f"Total loop iterations: {iteration}")
    return result["text"]


print("DEMO 1: Question that needs a tool (datetime)")
print("Expected: Loop runs TWICE (tool call + final answer)")
run_conversation("What time is it right now?")

print("\n\n" + "="*55)
print("DEMO 2: Question that needs a tool (weather)")
print("Expected: Loop runs TWICE (tool call + final answer)")
run_conversation("What's the weather in London?")

print("\n\n" + "="*55)
print("DEMO 3: Simple question — NO tool needed")
print("Expected: Loop runs ONCE (direct answer)")
run_conversation("What is 1+1?")

print("\n\n" + "="*55)
print("DEMO 4: Simple question — NO tool needed")
print("Expected: Loop runs ONCE (direct answer)")
run_conversation("What is the capital of France?")

print("\n\n" + "="*55)
print("DEMO 5: Question needing TWO tools")
print("Expected: Loop runs TWICE (2 tool calls + final answer)")
run_conversation("What's the weather in Tokyo and what time is it?")
