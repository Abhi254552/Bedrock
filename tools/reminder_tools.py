# ============================================================
# CONCEPT: Multi-Step Tool Chaining (Reminder System)
# ============================================================
# WHAT: Demonstrates how the LLM chains multiple tool calls in
#       sequence to solve a complex task. The LLM autonomously
#       decides the order of operations.
#
# EXAMPLE FLOW:
#   User: "Set a reminder to call my doctor in 3 days"
#   Step 1: LLM calls get_current_datetime() → "2025-04-13 14:30:00"
#   Step 2: LLM calls add_duration_to_datetime("2025-04-13 14:30:00", days=3)
#           → "2025-04-16 14:30:00"
#   Step 3: LLM calls set_reminder("Call doctor", "2025-04-16 14:30:00")
#           → Reminder saved!
#   Step 4: LLM gives final confirmation to user
#
# KEY INSIGHT:
#   The LLM DECIDES to call 3 tools in sequence without being told.
#   It understands: "I need the current time first, then I can
#   calculate the future time, then I can set the reminder."
#
# TOOLS:
#   - get_current_datetime() — returns now
#   - add_duration_to_datetime(date, days, hours, minutes) — date math
#   - set_reminder(text, datetime) — saves a reminder
#
# THIS DEMONSTRATES "AGENT REASONING":
#   The LLM breaks down a task into sub-steps automatically.
#   This is exactly how Bedrock Agents work with Action Groups.
# ============================================================

from groq import Groq
from datetime import datetime, timedelta
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"

def get_current_datetime(date_format="%Y-%m-%d %H:%M:%S"):
    """
    Returns the current date and time.
    date_format: strftime format string. Default: YYYY-MM-DD HH:MM:SS
    """
    return datetime.now().strftime(date_format)

def add_duration_to_datetime(date_str, days=0, hours=0, minutes=0):
    """
    Adds a duration to a date string and returns the new date.
    date_str: date string in format YYYY-MM-DD HH:MM:SS
    days:     number of days to add
    hours:    number of hours to add
    minutes:  number of minutes to add
    Returns the new date as a string.
    """
    if not date_str:
        raise ValueError("date_str cannot be empty")

    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        raise ValueError(f"Invalid date format: {date_str}. Use YYYY-MM-DD HH:MM:SS")

    new_dt = dt + timedelta(days=days, hours=hours, minutes=minutes)

    return new_dt.strftime("%Y-%m-%d %H:%M:%S")

reminders = []

def set_reminder(reminder_text, remind_at_datetime):
    """
    Sets a reminder for a specific date and time.
    reminder_text:     what to remind the user about
    remind_at_datetime: when to send the reminder (YYYY-MM-DD HH:MM:SS)
    Returns confirmation message.
    """
    if not reminder_text:
        raise ValueError("reminder_text cannot be empty")

    if not remind_at_datetime:
        raise ValueError("remind_at_datetime cannot be empty")

    try:
        datetime.strptime(remind_at_datetime, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        raise ValueError(f"Invalid datetime format: {remind_at_datetime}")

    reminder = {
        "text": reminder_text,
        "remind_at": remind_at_datetime,
        "created_at": get_current_datetime()
    }
    reminders.append(reminder)

    return f"✅ Reminder set! I'll remind you: '{reminder_text}' at {remind_at_datetime}"

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": """Returns the current date and time as a formatted string.
                           Use this tool FIRST before any time-based operations.
                           Always call this before adding durations or setting reminders
                           so you know the exact current time.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_format": {
                        "type": "string",
                        "description": "strftime format string. Use '%Y-%m-%d %H:%M:%S' for full datetime."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_duration_to_datetime",
            "description": """Adds days, hours, or minutes to a datetime string and returns the new datetime.
                           Use this tool to calculate future dates reliably.
                           Always use this instead of calculating dates manually.
                           Returns the new datetime as a YYYY-MM-DD HH:MM:SS string.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {
                        "type": "string",
                        "description": "Starting date in format YYYY-MM-DD HH:MM:SS"
                    },
                    "days": {
                        "type": "integer",
                        "description": "Number of days to add. Default is 0."
                    },
                    "hours": {
                        "type": "integer",
                        "description": "Number of hours to add. Default is 0."
                    },
                    "minutes": {
                        "type": "integer",
                        "description": "Number of minutes to add. Default is 0."
                    }
                },
                "required": ["date_str"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "set_reminder",
            "description": """Saves a reminder to be sent at a specific future datetime.
                           Use this tool after calculating the correct reminder datetime.
                           The reminder_text should clearly describe what to remind the user about.
                           Returns a confirmation message when the reminder is successfully saved.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "reminder_text": {
                        "type": "string",
                        "description": "What to remind the user about. Be specific and clear."
                    },
                    "remind_at_datetime": {
                        "type": "string",
                        "description": "When to send the reminder in format YYYY-MM-DD HH:MM:SS"
                    }
                },
                "required": ["reminder_text", "remind_at_datetime"]
            }
        }
    }
]

def run_tool(tool_name, tool_args):
    print(f"\n  → Running: {tool_name}({tool_args})")

    try:
        if tool_name == "get_current_datetime":
            result = get_current_datetime(**tool_args)

        elif tool_name == "add_duration_to_datetime":
            result = add_duration_to_datetime(**tool_args)

        elif tool_name == "set_reminder":
            result = set_reminder(**tool_args)

        else:
            result = f"Error: Unknown tool '{tool_name}'"

        print(f"  ← Result: {result}")
        return result

    except Exception as e:
        error_msg = f"Error running {tool_name}: {str(e)}"
        print(f"  ← {error_msg}")
        return error_msg

def chat_with_tools(user_request):
    print(f"\n{'='*55}")
    print(f"USER: {user_request}")
    print(f"{'='*55}")

    messages = [{"role": "user", "content": user_request}]

    while True:
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        response_message = response.choices[0].message

        if response_message.tool_calls:
            messages.append(response_message)

            for tool_call in response_message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)

                tool_result = run_tool(tool_name, tool_args)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(tool_result)
                })

        else:
            print(f"\nCLAUDE: {response_message.content}")
            return response_message.content

chat_with_tools("Set a reminder to call my doctor in 3 days")

chat_with_tools("Remind me to drink water in 2 hours")

chat_with_tools("Set a reminder for my team meeting in 1 day and 4 hours")

print(f"\n{'='*55}")
print("ALL SAVED REMINDERS:")
print(f"{'='*55}")
for r in reminders:
    print(f"  • {r['text']}  →  at {r['remind_at']}")