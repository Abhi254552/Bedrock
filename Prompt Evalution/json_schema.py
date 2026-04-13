# ============================================================
# CONCEPT: Tool Schema Design — Detailed Parameter Descriptions
# ============================================================
# WHAT: Demonstrates how to write a DETAILED tool schema with
#       rich parameter descriptions, enums, and optional fields.
#       The better you describe your tools, the more accurately
#       the LLM will call them.
#
# KEY IDEAS:
#   - Function description: Tell the LLM WHEN to use this tool
#     (e.g., "Use when user asks about weather or temperature")
#   - Parameter descriptions: Explain what each param expects
#     (e.g., "Use 'fahrenheit' if user is from the US")
#   - Enums: Constrain values to a fixed set (e.g., ["celsius", "fahrenheit"])
#   - Required vs Optional: Only "city" is required; "units" and
#     "include_forecast" are optional with smart defaults.
#
# TOOL USE FLOW:
#   1. User asks a question
#   2. LLM sees the tool schemas and decides which tool to call
#   3. LLM generates the arguments as JSON
#   4. We execute the function with those arguments
#   5. We send the result back to the LLM for a final answer
#
# WHY DETAILED SCHEMAS MATTER:
#   Vague schema → LLM guesses wrong arguments → bad results
#   Detailed schema → LLM picks correct arguments → reliable results
# ============================================================

from groq import Groq
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"

def get_weather(city, units="celsius", include_forecast=False):
    """
    city:             which city to get weather for
    units:            "celsius" or "fahrenheit"
    include_forecast: if True, include tomorrow's forecast too
    """
    weather_db = {
        "London":        {"temp_c": 12, "temp_f": 53,  "condition": "Rainy"},
        "New York":      {"temp_c": 22, "temp_f": 71,  "condition": "Sunny"},
        "Tokyo":         {"temp_c": 28, "temp_f": 82,  "condition": "Humid"},
        "San Francisco": {"temp_c": 16, "temp_f": 61,  "condition": "Foggy"},
    }

    if city not in weather_db:
        return f"No weather data for {city}"

    data = weather_db[city]
    temp = data["temp_c"] if units == "celsius" else data["temp_f"]
    unit_symbol = "°C" if units == "celsius" else "°F"

    result = f"Weather in {city}: {data['condition']}, {temp}{unit_symbol}"

    if include_forecast:
        result += f" | Tomorrow: slightly warmer, {temp + 2}{unit_symbol}"

    return result

tools = [
    {
        "type": "function",
        "function": {

            "name": "get_weather",

            "description": """Gets the current weather for a specific city.
                           Use this tool whenever the user asks about weather,
                           temperature, or whether to bring an umbrella.
                           Returns the current temperature and weather condition.
                           Supports both Celsius and Fahrenheit units.""",

            "parameters": {
                "type": "object",
                "properties": {

                    "city": {
                        "type": "string",
                        "description": """The name of the city to get weather for.
                                       Use the English city name, e.g. 'London', 'New York', 'Tokyo'.
                                       Do not include country names."""
                    },

                    "units": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": """Temperature unit to use in the response.
                                       Use 'celsius' for most countries.
                                       Use 'fahrenheit' if user is from the US or explicitly asks for it.
                                       Defaults to 'celsius' if not specified."""
                    },

                    "include_forecast": {
                        "type": "boolean",
                        "description": """Whether to include tomorrow's forecast.
                                       Set to true if user asks about tomorrow or future weather.
                                       Set to false (or omit) for current weather only."""
                    }
                },

                "required": ["city"]
            }
        }
    }
]

def run_tool(tool_name, tool_args):
    print(f"\n  → Tool: {tool_name}({tool_args})")
    if tool_name == "get_weather":
        result = get_weather(**tool_args)
        print(f"  ← Result: {result}")
        return result
    return "Unknown tool"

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
        msg = response.choices[0].message

        if msg.tool_calls:
            messages.append(msg)
            for tool_call in msg.tool_calls:
                name   = tool_call.function.name
                args   = json.loads(tool_call.function.arguments)
                result = run_tool(name, args)
                messages.append({
                    "role":         "tool",
                    "tool_call_id": tool_call.id,
                    "content":      str(result)
                })
        else:
            print(f"\nCLAUDE: {msg.content}")
            return msg.content

chat_with_tools("What's the weather in London?")

chat_with_tools("What's the temperature in New York in Fahrenheit?")

chat_with_tools("What's the weather in Tokyo today and tomorrow?")

chat_with_tools("Will it be warm in San Francisco tomorrow? Show me in Fahrenheit.")