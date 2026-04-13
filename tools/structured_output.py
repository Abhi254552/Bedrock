# ============================================================
# CONCEPT: Structured Output via Tool Use (Schema Extraction)
# ============================================================
# WHAT: Uses tool_choice to FORCE the LLM to output structured
#       data by calling a "fake" tool. The tool is never actually
#       executed — the tool ARGUMENTS themselves are the output.
#
# THE TRICK:
#   1. Define a tool schema with the exact JSON structure you want
#      (e.g., title, author, topics, sentiment)
#   2. Force the LLM to call that specific tool:
#      tool_choice={"type":"function", "function":{"name":"save_article_details"}}
#   3. The LLM fills in the arguments with extracted data
#   4. We parse the arguments as our structured output
#   5. We NEVER actually run the "save_article_details" function
#
# WHY THIS IS BETTER THAN PROMPTING FOR JSON:
#   Old way: "Return JSON with title and author"
#     → LLM might add "Sure! Here's the JSON:" before it
#     → Might wrap in ```json``` markdown
#     → Might have invalid JSON
#   New way: Tool schema forces EXACT structure, ALWAYS valid JSON
#
# DEMOS:
#   1. Extract article metadata (title, author, topics, sentiment)
#   2. Extract product review data (name, price, rating, pros, cons)
#   3. Side-by-side comparison: old prompt way vs new tool way
#
# THIS PATTERN IS USED IN PRODUCTION for:
#   Entity extraction, form filling, data scraping, content analysis
# ============================================================

from groq import Groq
import json
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"


def extract_structured_data(prompt, tool_schema):
    """
    Forces Claude to call a specific tool.
    Returns the tool arguments as structured data (dict).
    We NEVER actually run the tool — the arguments ARE the data.
    """
    tool_name = tool_schema["function"]["name"]

    response = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        tools=[tool_schema],
        tool_choice={"type": "function", "function": {"name": tool_name}}
    )

    msg = response.choices[0].message

    if msg.tool_calls:
        arguments = msg.tool_calls[0].function.arguments
        return json.loads(arguments)

    return {}


article_text = """
    Claude AI: Revolutionizing Enterprise Software Development
    By Sarah Chen, Senior Technology Correspondent

    Anthropic's Claude AI assistant has emerged as a game-changing tool
    for enterprise software teams. Companies like Salesforce and Adobe
    are reporting 40% productivity gains after integrating Claude into
    their development workflows.

    The system excels at three key areas: code review, documentation
    generation, and debugging complex systems. Unlike previous AI tools,
    Claude maintains context across long conversations, making it ideal
    for large codebases.

    Security remains a top concern, but Claude's built-in safety features
    and Anthropic's responsible AI practices have helped enterprises
    overcome adoption barriers. The tool supports Python, JavaScript,
    Java, and over 20 other programming languages.
"""


article_tool_schema = {
    "type": "function",
    "function": {
        "name": "save_article_details",
        "description": "Saves extracted article information to the database.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "The title of the article"
                },
                "author": {
                    "type": "string",
                    "description": "The author's full name"
                },
                "topics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of key topics mentioned in the article"
                },
                "sentiment": {
                    "type": "string",
                    "enum": ["positive", "negative", "neutral"],
                    "description": "Overall sentiment of the article"
                },
                "companies_mentioned": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of company names mentioned"
                },
                "productivity_gain_percentage": {
                    "type": "integer",
                    "description": "Any productivity percentage mentioned, or 0 if none"
                }
            },
            "required": ["title", "author", "topics", "sentiment"]
        }
    }
}

print("="*55)
print("DEMO 1: Extract article details")
print("="*55)

prompt = f"""
Analyze the article below and extract key information.
Call the save_article_details tool with the extracted data.

<article>
{article_text}
</article>
"""

result = extract_structured_data(prompt, article_tool_schema)

print("\nExtracted data:")
print(json.dumps(result, indent=2))

print(f"\nTitle:    {result.get('title')}")
print(f"Author:   {result.get('author')}")
print(f"Topics:   {result.get('topics')}")
print(f"Sentiment: {result.get('sentiment')}")
print(f"Companies: {result.get('companies_mentioned')}")
print(f"Productivity gain: {result.get('productivity_gain_percentage')}%")


product_review = """
    Reviewed the Sony WH-1000XM5 headphones.
    Price: $349.99
    Rating: 4.5 out of 5 stars

    These are absolutely incredible headphones. The noise cancellation
    is the best I've ever experienced — completely blocks out office noise.
    Battery life is fantastic at 30 hours. Sound quality is rich and warm.

    The only downside is they feel slightly tight after 3+ hours of wear.
    Build quality feels premium. Highly recommend for office workers.
"""

product_tool_schema = {
    "type": "function",
    "function": {
        "name": "save_product_review",
        "description": "Saves extracted product review data.",
        "parameters": {
            "type": "object",
            "properties": {
                "product_name": {
                    "type": "string",
                    "description": "Name of the product being reviewed"
                },
                "price": {
                    "type": "number",
                    "description": "Product price as a number"
                },
                "rating": {
                    "type": "number",
                    "description": "Rating out of 5"
                },
                "pros": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of positive points"
                },
                "cons": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of negative points"
                },
                "recommended": {
                    "type": "boolean",
                    "description": "Whether the reviewer recommends the product"
                },
                "best_for": {
                    "type": "string",
                    "description": "Who this product is best suited for"
                }
            },
            "required": ["product_name", "price", "rating", "pros", "cons", "recommended"]
        }
    }
}

print("\n\n" + "="*55)
print("DEMO 2: Extract product review")
print("="*55)

prompt2 = f"""
Extract all key information from this product review.
Call the save_product_review tool with the extracted data.

<review>
{product_review}
</review>
"""

result2 = extract_structured_data(prompt2, product_tool_schema)

print("\nExtracted data:")
print(json.dumps(result2, indent=2))


print("\n\n" + "="*55)
print("DEMO 3: Old way vs New way comparison")
print("="*55)

print("\nOLD WAY (prompt-based):")
response_old = client.chat.completions.create(
    model=model_id,
    messages=[{
        "role": "user",
        "content": f"Extract title and author from this article as JSON:\n{article_text}"
    }]
)
print("Claude returned:")
print(response_old.choices[0].message.content[:300])
print("← Notice: includes extra text, markdown, explanation...")

print("\nNEW WAY (tool-based):")
result_new = extract_structured_data(
    f"Extract key info from this article:\n{article_text}",
    article_tool_schema
)
print("Claude returned:")
print(json.dumps({"title": result_new.get("title"), "author": result_new.get("author")}, indent=2))
print("← Notice: ONLY the data, perfectly structured, no extra text!")
