# ============================================================
# CONCEPT: Text Editor Tool — LLM-Powered File Operations
# ============================================================
# WHAT: Builds a complete "agentic coding assistant" that can
#       read, create, edit, and fix files — all driven by the LLM.
#       The LLM decides WHICH file operation to perform based on
#       the user's natural language request.
#
# HOW IT WORKS:
#   1. TextEditorTool class provides file operations:
#      view(), str_replace(), create(), insert(), undo_edit()
#   2. A JSON tool schema describes these operations to the LLM
#   3. The LLM receives a user request + tool schema
#   4. LLM decides which operation to call and with what arguments
#   5. We execute the operation and return the result
#   6. LLM loops: it may call multiple operations in sequence
#      (e.g., view a file first, then edit it)
#
# KEY PATTERN: "Agentic Loop"
#   User request → LLM decides tool → Execute tool → Return result
#   → LLM decides next tool → ... → LLM gives final answer
#
#   The loop runs until finish_reason != "tool_calls" (LLM is done).
#
# THIS IS THE PATTERN behind Cursor, GitHub Copilot, and similar
# AI coding assistants. The LLM is the "brain" that decides what
# to do, and tools are the "hands" that execute actions.
# ============================================================

from groq import Groq
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"

WORKSPACE = r"c:\Users\abbhosale\OneDrive - Warner Bros. Discovery\Desktop\Bedrock\workspace"
os.makedirs(WORKSPACE, exist_ok=True)


class TextEditorTool:
    """
    Handles all file operations Claude requests.
    Claude sends commands, this class executes them.
    """

    def view(self, path, view_range=None):
        full_path = os.path.join(WORKSPACE, path)

        if os.path.isdir(full_path):
            items = os.listdir(full_path)
            return f"Directory contents of {path}:\n" + "\n".join(items)

        if not os.path.exists(full_path):
            return f"File not found: {path}"

        with open(full_path, "r") as f:
            lines = f.readlines()

        if view_range:
            start, end = view_range[0] - 1, view_range[1]
            lines = lines[start:end]

        numbered = [f"{i+1}| {line}" for i, line in enumerate(lines)]
        return "".join(numbered)

    def str_replace(self, path, old_str, new_str):
        full_path = os.path.join(WORKSPACE, path)

        if not os.path.exists(full_path):
            return f"File not found: {path}"

        with open(full_path, "r") as f:
            content = f.read()

        if old_str not in content:
            return f"Text not found in {path}: '{old_str[:50]}...'"

        new_content = content.replace(old_str, new_str, 1)

        with open(full_path, "w") as f:
            f.write(new_content)

        return f"Successfully replaced text in {path}"

    def create(self, path, file_text=""):
        full_path = os.path.join(WORKSPACE, path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)

        with open(full_path, "w") as f:
            f.write(file_text)

        return f"Created file: {path}"

    def insert(self, path, insert_line, new_str):
        full_path = os.path.join(WORKSPACE, path)

        if not os.path.exists(full_path):
            return f"File not found: {path}"

        with open(full_path, "r") as f:
            lines = f.readlines()

        lines.insert(insert_line, new_str + "\n")

        with open(full_path, "w") as f:
            f.writelines(lines)

        return f"Inserted text at line {insert_line} in {path}"

    def undo_edit(self, path):
        return f"Undo not implemented in this demo"


text_editor = TextEditorTool()


text_editor_schema = {
    "type": "function",
    "function": {
        "name": "str_replace_editor",
        "description": """A text editor tool for viewing and editing files.
                       Use 'view' to read files or directories.
                       Use 'str_replace' to replace text in a file.
                       Use 'create' to create new files.
                       Use 'insert' to insert text at a specific line.""",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "enum": ["view", "str_replace", "create", "insert", "undo_edit"],
                    "description": "The command to execute"
                },
                "path": {
                    "type": "string",
                    "description": "File or directory path (relative to workspace)"
                },
                "old_str": {
                    "type": "string",
                    "description": "Text to replace (for str_replace command)"
                },
                "new_str": {
                    "type": "string",
                    "description": "New text to insert (for str_replace or insert)"
                },
                "file_text": {
                    "type": "string",
                    "description": "Full content for new file (for create command)"
                },
                "insert_line": {
                    "type": "integer",
                    "description": "Line number to insert at (for insert command)"
                },
                "view_range": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Line range [start, end] to view"
                }
            },
            "required": ["command", "path"]
        }
    }
}


def run_editor_command(tool_input):
    command = tool_input.get("command", "")
    path    = tool_input.get("path", "")

    print(f"\n    EDITOR: {command} → {path}")

    if command == "view":
        return text_editor.view(path, tool_input.get("view_range"))

    elif command == "str_replace":
        old_str = tool_input.get("old_str", "")
        new_str = tool_input.get("new_str", "")
        print(f"    Replacing: '{old_str[:40]}...' → '{new_str[:40]}...'")
        return text_editor.str_replace(path, old_str, new_str)

    elif command == "create":
        file_text = tool_input.get("file_text", "")
        print(f"    Creating with {len(file_text)} chars of content")
        return text_editor.create(path, file_text)

    elif command == "insert":
        return text_editor.insert(path, tool_input.get("insert_line", 0),
                                   tool_input.get("new_str", ""))

    elif command == "undo_edit":
        return text_editor.undo_edit(path)

    return f"Unknown command: {command}"


def run_conversation(user_request):
    print(f"\n{'='*55}")
    print(f"USER: {user_request}")
    print(f"{'='*55}")

    messages   = [{"role": "user", "content": user_request}]
    iterations = 0

    while True:
        iterations += 1
        print(f"\n[Iteration {iterations}]")

        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=[text_editor_schema],
            tool_choice="auto"
        )

        msg         = response.choices[0].message
        stop_reason = response.choices[0].finish_reason

        print(f"  stop_reason: {stop_reason}")
        if msg.content:
            print(f"  text: {msg.content[:80]}")

        messages.append(msg)

        if stop_reason == "tool_calls":
            for tc in msg.tool_calls:
                tool_args = json.loads(tc.function.arguments)
                result    = run_editor_command(tool_args)
                print(f"    Result: {result[:100]}")

                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "content":      str(result)
                })
        else:
            break

    print(f"\nCLAUDE: {msg.content}")
    print(f"Iterations: {iterations}")


with open(os.path.join(WORKSPACE, "main.py"), "w") as f:
    f.write("""def greet(name):
    print(f"Hello {name}")

def calculate_area(width, height):
    return width * height

greet("World")
""")

print("DEMO 1: Ask Claude to READ a file and describe it")
run_conversation("Look at main.py and give me a one-sentence description of what it does.")

print("\n\n" + "="*55)
print("DEMO 2: Ask Claude to ADD a function to a file")
run_conversation("Add a function called 'square' that returns a number squared to main.py")

print("\n\n" + "="*55)
print("DEMO 3: Ask Claude to CREATE a new test file")
run_conversation("Create a file called test_main.py that tests the functions in main.py")

print("\n\n" + "="*55)
print("DEMO 4: Ask Claude to FIX a bug")

with open(os.path.join(WORKSPACE, "buggy.py"), "w") as f:
    f.write("""def divide(a, b):
    return a / b

result = divide(10, 0)
print(result)
""")

run_conversation("Look at buggy.py, find the bug, and fix it safely.")

print("\n\nFinal state of main.py:")
print(text_editor.view("main.py"))
