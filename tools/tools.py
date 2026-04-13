# ============================================================
# CONCEPT: Introduction to Tool Use (Function Calling)
# ============================================================
# WHAT: Teaches the fundamental "tool use" pattern where an LLM
#       can call external functions to get real-world data it
#       doesn't have (weather, prices, calculations).
#
# THE 4-STEP TOOL USE FLOW:
#   1. SEND:    User question + tool schemas → LLM
#   2. DECIDE:  LLM returns a tool_call (name + arguments) OR
#               answers directly if no tool is needed
#   3. EXECUTE: We run the function locally with LLM's arguments
#   4. RESPOND: Send tool result back to LLM → LLM writes final answer
#
# TOOLS DEFINED HERE:
#   - get_weather(city) — returns simulated weather data
#   - get_bitcoin_price() — returns simulated crypto price
#   - calculate(expression) — evaluates math expressions
#
# KEY INSIGHT:
#   The LLM doesn't execute code. It only DECIDES which function
#   to call and what arguments to pass. YOUR code runs the function
#   and sends the result back.
#
# THIS IS THE PATTERN behind ChatGPT plugins, Bedrock Agent
# Action Groups, and any LLM that interacts with the real world.
# ============================================================

from groq import Groq
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"

def get_weather(city):
    """
    In a real app, this would call a weather API like OpenWeatherMap.
    For learning, we simulate the response.
    """
    fake_weather_data = {
        "San Francisco": {"temp": "18°C", "condition": "Foggy", "humidity": "85%"},
        "New York":      {"temp": "25°C", "condition": "Sunny", "humidity": "60%"},
        "London":        {"temp": "12°C", "condition": "Rainy", "humidity": "90%"},
        "Tokyo":         {"temp": "30°C", "condition": "Humid", "humidity": "75%"},
    }
    if city in fake_weather_data:
        data = fake_weather_data[city]
        return f"Weather in {city}: {data['condition']}, {data['temp']}, Humidity: {data['humidity']}"
    return f"Weather data not available for {city}"

def get_bitcoin_price():
    """
    In a real app, this would call a crypto API like CoinGecko.
    For learning, we simulate the response.
    """
    return "Bitcoin current price: $67,234 USD (simulated live data)"

def calculate(expression):
    """
    Safely evaluates a math expression.
    Example: calculate("15 * 8 + 200") → "Result: 320"
    """
    try:
        result = eval(expression)
        return f"Result: {result}"
    except:
        return "Could not calculate that expression"

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city. Use this when user asks about weather.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city name, e.g. San Francisco"
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_bitcoin_price",
            "description": "Get the current Bitcoin price. Use when user asks about Bitcoin or crypto price.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate a math expression. Use when user asks for a calculation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression to evaluate, e.g. '15 * 8 + 200'"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

def run_tool(tool_name, tool_args):
    print(f"  [Running tool: {tool_name} with args: {tool_args}]")

    if tool_name == "get_weather":
        return get_weather(tool_args["city"])

    elif tool_name == "get_bitcoin_price":
        return get_bitcoin_price()

    elif tool_name == "calculate":
        return calculate(tool_args["expression"])

    else:
        return f"Unknown tool: {tool_name}"

def chat_with_tools(user_question):
    print(f"\n{'='*55}")
    print(f"USER: {user_question}")
    print(f"{'='*55}")

    messages = [{"role": "user", "content": user_question}]

    print("STEP 1-2: Sending question + tools to Claude...")

    response = client.chat.completions.create(
        model=model_id,
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

    response_message = response.choices[0].message

    if response_message.tool_calls:
        print(f"STEP 2: Claude is requesting a tool call!")

        messages.append(response_message)

        for tool_call in response_message.tool_calls:
            tool_name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments)

            print(f"STEP 3: Running tool '{tool_name}'...")
            tool_result = run_tool(tool_name, tool_args)
            print(f"  Tool result: {tool_result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result
            })

        print("STEP 4: Sending tool results back to Claude for final answer...")

        final_response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=tools
        )
        final_answer = final_response.choices[0].message.content

    else:
        print("No tool needed — Claude answered from its own knowledge")
        final_answer = response_message.content

    print(f"\nCLAUDE: {final_answer}")
    return final_answer

chat_with_tools("What's the weather like in San Francisco right now?")

chat_with_tools("What is the current price of Bitcoin?")

chat_with_tools("If I buy 15 items at $8 each plus $20 shipping, what's my total?")

chat_with_tools("What is the capital of France?")

chat_with_tools("Should I carry an umbrella in London today?")