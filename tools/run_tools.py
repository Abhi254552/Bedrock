# ============================================================
# CONCEPT: run_tools() — Processing Multiple Tool Calls
# ============================================================
# WHAT: Builds a reusable run_tools() function that processes
#       ALL tool calls the LLM requests in one response.
#       Handles multiple simultaneous tool calls and errors.
#
# WHY MULTIPLE TOOLS?
#   User: "What's the weather in Tokyo and what time is it?"
#   LLM returns TWO tool_calls in one response:
#     [0] get_weather({city: "Tokyo"})
#     [1] get_time({})
#   We must run BOTH and return BOTH results.
#
# ERROR HANDLING:
#   If a tool fails (e.g., divide by zero), we catch the exception
#   and return "Error: ..." instead of crashing. The LLM then
#   gracefully explains the error to the user.
#
# KEY PATTERN:
#   run_tools(tool_calls) → list of tool result messages
#   Each result has: role="tool", tool_call_id=id, content=result
#   The tool_call_id must match the LLM's request so it knows
#   which result belongs to which tool call.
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

def calculate(expression):
    try:
        return str(eval(expression))
    except:
        raise Exception(f"Cannot evaluate: {expression}")


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city.",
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
            "description": "Get current time.",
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
                    "expression": {"type": "string"}
                },
                "required": ["expression"]
            }
        }
    }
]


def run_single_tool(tool_name, tool_input):
    """
    Runs ONE tool by name, passing tool_input as keyword arguments.
    **tool_input unpacks {"city": "London"} into city="London"
    """
    if tool_name == "get_weather":
        return get_weather(**tool_input)
    elif tool_name == "get_time":
        return get_time(**tool_input)
    elif tool_name == "calculate":
        return calculate(**tool_input)
    else:
        raise Exception(f"Unknown tool: {tool_name}")


def run_tools(tool_calls):
    """
    Processes ALL tool calls Claude requested.
    Returns a list of tool result messages.

    For each tool call:
      1. Extract id, name, arguments
      2. Run the function
      3. Package result with matching id
      4. Handle errors gracefully
    """
    tool_results = []

    for tool_call in tool_calls:
        tool_call_id = tool_call.id
        tool_name    = tool_call.function.name
        tool_input   = json.loads(tool_call.function.arguments)

        print(f"\n  Processing tool: {tool_name}")
        print(f"  tool_call_id:   {tool_call_id}")
        print(f"  tool_input:     {tool_input}")

        try:
            tool_output = run_single_tool(tool_name, tool_input)

            tool_result = {
                "role":         "tool",
                "tool_call_id": tool_call_id,
                "content":      str(tool_output)
            }
            print(f"  result:         {tool_output} ✅")

        except Exception as e:
            tool_result = {
                "role":         "tool",
                "tool_call_id": tool_call_id,
                "content":      f"Error: {e}"
            }
            print(f"  result:         ERROR - {e} ❌")

        tool_results.append(tool_result)

    return tool_results


def chat_with_tools(user_question):
    print(f"\n{'='*55}")
    print(f"USER: {user_question}")
    print(f"{'='*55}")

    messages = [{"role": "user", "content": user_question}]

    while True:
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        msg           = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        if finish_reason == "tool_calls":
            print(f"\nClaude wants {len(msg.tool_calls)} tool(s):")

            messages.append(msg)

            tool_results = run_tools(msg.tool_calls)

            for result in tool_results:
                messages.append(result)

            print(f"\nAll tools done. Sending results back to Claude...")

        else:
            print(f"\nCLAUDE: {msg.content}")
            return msg.content


print("DEMO 1: Single tool call")
chat_with_tools("What's the weather in London?")

print("\n\nDEMO 2: Tool with error handling")
chat_with_tools("Calculate 15 divided by 0")

print("\n\nDEMO 3: See run_tools processing multiple tools")

messages = [{"role": "user", "content": "What's the weather in Tokyo and what time is it?"}]

response = client.chat.completions.create(
    model=model_id,
    messages=messages,
    tools=tools,
    tool_choice="auto"
)

msg = response.choices[0].message

if msg.tool_calls:
    print(f"\nClaude requested {len(msg.tool_calls)} tool(s):")
    for i, tc in enumerate(msg.tool_calls):
        print(f"  Tool {i+1}: {tc.function.name} | id={tc.id}")

    messages.append(msg)
    tool_results = run_tools(msg.tool_calls)

    print(f"\nAll {len(tool_results)} results packaged:")
    for r in tool_results:
        print(f"  tool_call_id={r['tool_call_id']} → content='{r['content']}'")

    for r in tool_results:
        messages.append(r)

    final = client.chat.completions.create(
        model=model_id,
        messages=messages,
        tools=tools
    )
    print(f"\nCLAUDE FINAL: {final.choices[0].message.content}")
