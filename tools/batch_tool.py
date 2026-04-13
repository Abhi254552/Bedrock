# ============================================================
# CONCEPT: Batch Tool — Running Multiple Tools in One Call
# ============================================================
# WHAT: Introduces a "meta-tool" called batch_tool that lets
#       the LLM invoke MULTIPLE functions simultaneously in a
#       single tool call, instead of making separate sequential calls.
#
# THE PROBLEM:
#   User: "Weather in London, Tokyo, and Paris?"
#   Without batch: LLM calls get_weather 3 times → 3 round trips
#   With batch:    LLM calls batch_tool once → all 3 run at once
#
# HOW IT WORKS:
#   batch_tool receives a list of "invocations":
#     [
#       {"name": "get_weather", "arguments": '{"city": "London"}'},
#       {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
#       {"name": "get_weather", "arguments": '{"city": "Paris"}'}
#     ]
#   It loops through each, runs the function, collects results,
#   and returns all results in one response.
#
# WHY THIS MATTERS:
#   - Fewer round trips = faster responses
#   - Lower latency for users
#   - This pattern is used in production for efficiency
#   - Similar to Promise.all() in JavaScript
# ============================================================

from groq import Groq
from datetime import datetime, timedelta
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"


def get_weather(city):
    data = {
        "London":   "Rainy, 12°C",
        "New York": "Sunny, 22°C",
        "Tokyo":    "Humid, 28°C",
        "Paris":    "Cloudy, 15°C",
    }
    return data.get(city, f"No data for {city}")

def add_days_to_date(date_str, days):
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    result = dt + timedelta(days=int(days))
    return result.strftime("%Y-%m-%d")

def get_current_datetime():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_single_tool(tool_name, tool_args):
    if tool_name == "get_weather":
        return get_weather(**tool_args)
    elif tool_name == "add_days_to_date":
        return add_days_to_date(**tool_args)
    elif tool_name == "get_current_datetime":
        return get_current_datetime()
    elif tool_name == "batch_tool":
        return run_batch(tool_args)
    else:
        raise Exception(f"Unknown tool: {tool_name}")


def run_batch(tool_input):
    """
    The batch function.
    Receives a list of tool invocations.
    Runs each one and returns ALL results together.

    tool_input = {
        "invocations": [
            {"name": "get_weather", "arguments": '{"city": "London"}'},
            {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
        ]
    }
    """
    print(f"\n    BATCH: Running {len(tool_input['invocations'])} tools at once!")

    batch_output = []

    for i, invocation in enumerate(tool_input["invocations"]):
        tool_name = invocation["name"]
        args      = json.loads(invocation["arguments"])

        print(f"    [{i+1}] Running {tool_name}({args})")

        tool_output = run_single_tool(tool_name, args)

        print(f"    [{i+1}] Result: {tool_output}")

        batch_output.append({
            "tool_name": tool_name,
            "output":    tool_output
        })

    print(f"    BATCH: All {len(batch_output)} tools done!")
    return batch_output


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a single city.",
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
            "name": "add_days_to_date",
            "description": "Add days to a date and return the new date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                    "days":     {"type": "integer", "description": "Number of days to add"}
                },
                "required": ["date_str", "days"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "batch_tool",
            "description": """Use this to invoke MULTIPLE tools simultaneously in a single call.
                           ALWAYS use this when you need to call more than one tool.
                           This is faster than calling tools one by one.
                           Pass a list of invocations, each with a tool name and JSON arguments.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "invocations": {
                        "type": "array",
                        "description": "List of tool calls to run simultaneously",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "The tool name to call"
                                },
                                "arguments": {
                                    "type": "string",
                                    "description": "Tool arguments as a JSON string e.g. '{\"city\": \"London\"}'"
                                }
                            },
                            "required": ["name", "arguments"]
                        }
                    }
                },
                "required": ["invocations"]
            }
        }
    }
]


def run_tools(tool_calls):
    results = []
    for tc in tool_calls:
        tool_name = tc.function.name
        tool_args = json.loads(tc.function.arguments)

        try:
            output = run_single_tool(tool_name, tool_args)
            results.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      json.dumps(output)
            })
        except Exception as e:
            results.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      f"Error: {e}"
            })
    return results


def run_conversation(user_question):
    print(f"\n{'='*55}")
    print(f"USER: {user_question}")
    print(f"{'='*55}")

    messages   = [{"role": "user", "content": user_question}]
    iterations = 0

    while True:
        iterations += 1
        print(f"\n[Iteration {iterations}]")

        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        msg         = response.choices[0].message
        stop_reason = response.choices[0].finish_reason

        print(f"  stop_reason: {stop_reason}")

        if msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"  tool called: {tc.function.name}")

        messages.append(msg)

        if stop_reason == "tool_calls":
            tool_results = run_tools(msg.tool_calls)
            for tr in tool_results:
                messages.append(tr)
        else:
            break

    print(f"\nFINAL: {msg.content}")
    print(f"Total iterations: {iterations}")


print("DEMO 1: WITHOUT batch tool thinking")
print("Ask for weather in 3 cities — Claude might call 3 separate tools")
run_conversation("What is the weather in London, Tokyo, and Paris?")


print("\n\n" + "="*55)
print("DEMO 2: Date calculations — perfect for batching")
print("Both calculations are INDEPENDENT — can run at same time")
run_conversation(
    "What date is March 12th 2025 + 50 days? "
    "Also what date is March 12th 2025 + 100 days?"
)


print("\n\n" + "="*55)
print("DEMO 3: Mixed tools — batch should handle all at once")
run_conversation(
    "What is the weather in London and New York, "
    "and what is the current date and time?"
)
