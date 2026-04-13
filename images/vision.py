# ============================================================
# CONCEPT: Vision (Multimodal) — Sending Images to an LLM
# ============================================================
# WHAT: Demonstrates how to send images alongside text to a
#       vision-capable LLM. The model "sees" the image and
#       answers questions about it.
#
# KEY TECHNICAL DETAILS:
#   - Vision model: meta-llama/llama-4-scout-17b-16e-instruct
#     (the normal text model can't see images)
#   - Images must be converted to BASE64 text encoding
#     because JSON APIs can't transmit raw binary bytes
#   - Message format uses "content" as a LIST of parts:
#     [{"type": "image_url", "url": "data:image/png;base64,..."},
#      {"type": "text", "text": "your question"}]
#
# DEMOS:
#   1. Single image assessment (fire risk for one property)
#   2. Batch assessment (loop through 7 properties, same prompt)
#   3. Compare two images side by side in one message
#   4. One-shot prompting: show an EXAMPLE assessment first,
#      then assess a new image using the same format
#
# REAL-WORLD USE CASES:
#   - Insurance: property risk assessment from satellite images
#   - Medical: analyzing X-rays or scans
#   - E-commerce: product photo analysis
#   - Architecture: diagram understanding for RAG
#
# BEDROCK vs GROQ FORMAT:
#   Bedrock: sends raw bytes directly in "image" field
#   Groq:    sends base64-encoded string in "image_url" field
#   Both achieve the same result — just different API shapes.
# ============================================================

import sys
import io
import os
import base64
from groq import Groq

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ─────────────────────────────────────────────────────────────────
# CLIENT SETUP
# ─────────────────────────────────────────────────────────────────
# We use meta-llama/llama-4-scout-17b-16e-instruct
# because it supports VISION (can see images)
# Our normal model llama-3.3-70b-versatile is text-only

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
vision_model = "meta-llama/llama-4-scout-17b-16e-instruct"

# ─────────────────────────────────────────────────────────────────
# HOW THE ORIGINAL BOTO3 CODE WORKED vs HOW GROQ WORKS
# ─────────────────────────────────────────────────────────────────
#
# ORIGINAL (AWS Bedrock boto3 format):
#   add_user_message(messages, [
#       {"image": {"format": "png", "source": {"bytes": image_bytes}}},
#       {"text": "What do you see?"}
#   ])
#
# GROQ FORMAT:
#   You must convert image to BASE64 (text representation of image bytes)
#   Then send as "image_url" with "data:image/png;base64,..." prefix
#
# WHY BASE64?
#   Images are binary data (raw bytes like 255, 0, 128...)
#   JSON (which the API uses) cannot contain raw binary data
#   Base64 converts binary → safe text string
#   Example: [255, 0, 128] → "AAAAAAA=" (text, safe in JSON)
# ─────────────────────────────────────────────────────────────────

def load_image_as_base64(image_path):
    """
    Step 1: Open the image file and read its raw bytes
    Step 2: Convert those bytes to base64 text
    Step 3: Decode to a string (base64 gives bytes, we need string)

    Example:
        image file = millions of binary numbers
        base64     = "iVBORw0KGgoAAAANSUhEUgAA..."  (long text string)
    """
    with open(image_path, "rb") as f:    # "rb" = read binary
        image_bytes = f.read()           # raw bytes of the image
    base64_string = base64.b64encode(image_bytes).decode("utf-8")
    return base64_string


def chat_with_image(image_path, question, show_image_path=True):
    """
    Send ONE image + ONE question to Claude.
    Returns Claude's text response.

    MESSAGE STRUCTURE:
        role: "user"
        content: [
            { type: "image_url",  url: "data:image/png;base64,..." },
            { type: "text",       text: "your question here"        }
        ]

    This is different from text-only messages which are just:
        { role: "user", content: "your question" }
    """
    if show_image_path:
        print(f"  Sending image: {os.path.basename(image_path)}")

    base64_image = load_image_as_base64(image_path)

    response = client.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            # "data:image/png;base64," is a URL prefix
                            # that tells the model: "this is a base64 PNG image"
                            "url": f"data:image/png;base64,{base64_image}"
                        }
                    },
                    {
                        "type": "text",
                        "text": question
                    }
                ]
            }
        ]
    )

    return response.choices[0].message.content


def chat_with_multiple_images(image_paths, question):
    """
    Send MULTIPLE images + ONE question to Claude.
    Claude can compare all images together.

    MESSAGE STRUCTURE:
        content: [
            { type: "image_url", url: "...image1..." },
            { type: "image_url", url: "...image2..." },
            { type: "image_url", url: "...image3..." },
            { type: "text",      text: "your question" }
        ]

    All images go first, then your question at the end.
    """
    content_parts = []

    for path in image_paths:
        base64_image = load_image_as_base64(path)
        content_parts.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{base64_image}"
            }
        })
        print(f"  Added image: {os.path.basename(path)}")

    content_parts.append({
        "type": "text",
        "text": question
    })

    response = client.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": content_parts
            }
        ]
    )

    return response.choices[0].message.content


# ─────────────────────────────────────────────────────────────────
# THE FIRE RISK ASSESSMENT PROMPT
# (same as in the original notebook, slightly adapted)
# ─────────────────────────────────────────────────────────────────
#
# WHY IS THIS PROMPT SO DETAILED?
#   Bad prompt: "Is this property risky?"
#     → Claude gives vague answer, inconsistent across properties
#
#   Good prompt: Step-by-step instructions with clear criteria
#     → Claude gives structured, consistent, comparable results
#     → You can automate decisions based on the numeric score
# ─────────────────────────────────────────────────────────────────

fire_risk_prompt = """
Analyze the attached satellite image of a property with these specific steps:

1. RESIDENCE IDENTIFICATION
   Find the main house on the property.
   Describe where it is relative to the trees and roads.

2. TREE DENSITY ANALYSIS
   How densely packed are the trees?
   Are they touching each other (continuous canopy) or spread apart?
   Could fire spread easily from tree to tree toward the house?

3. ACCESS ASSESSMENT
   Can a fire truck easily reach the house?
   Are there wide clear roads/driveways or narrow/blocked paths?

4. ROOF OVERHANG ANALYSIS
   Are any tree branches hanging directly over the roof?
   Estimate: 0-25%, 25-50%, 50-75%, or 75-100% of roof covered by branches?

5. FIRE RISK RATING
   Based on the above, assign ONE of these ratings:
   - Rating 1 (Low Risk):    Trees well-spaced, clear access, no roof overhang
   - Rating 2 (Moderate):    Some clustered trees, adequate access, minor overhang
   - Rating 3 (High Risk):   Dense trees, limited access, significant overhang
   - Rating 4 (Severe Risk): Continuous tree canopy, blocked access, heavy overhang

Write one sentence for each point (1-4), then state the final numeric rating (1-4) with a brief reason.
"""


# ─────────────────────────────────────────────────────────────────
# DEMO 1: SINGLE IMAGE ASSESSMENT
# ─────────────────────────────────────────────────────────────────

print("=" * 60)
print("DEMO 1: ASSESS ONE PROPERTY — prop3.png")
print("=" * 60)
print("""
WHAT IS HAPPENING:
  1. We open prop3.png and convert it to base64 text
  2. We send it to Claude with the structured fire risk prompt
  3. Claude "looks" at the image and evaluates each factor
  4. Claude returns a structured assessment with a 1-4 rating
""")

script_dir = os.path.dirname(os.path.abspath(__file__))
result = chat_with_image(os.path.join(script_dir, "prop3.png"), fire_risk_prompt)
print("Claude's Assessment:")
print(result)


# ─────────────────────────────────────────────────────────────────
# DEMO 2: BATCH ASSESSMENT — ALL 7 PROPERTIES
# ─────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 60)
print("DEMO 2: BATCH ASSESS ALL 7 PROPERTIES")
print("=" * 60)
print("""
WHAT IS HAPPENING:
  We loop through all 7 property images.
  Send each one to Claude with the SAME prompt.
  Collect a risk rating for each.
  
  This simulates a real insurance company processing
  thousands of properties automatically.
  
  Same prompt = consistent, comparable results.
""")

# Quick scoring prompt — just get the number, fast and cheap
quick_prompt = """
Look at this satellite property image.
Assign a fire risk rating:
  1 = Low Risk
  2 = Moderate Risk  
  3 = High Risk
  4 = Severe Risk

Reply with ONLY: "Rating: X — [one sentence reason]"
"""

properties = [os.path.join(script_dir, f"prop{i}.png") for i in range(1, 8)]
results = []

print(f"{'Property':<12} {'Assessment'}")
print("-" * 60)

for prop_path in properties:
    prop_name = os.path.basename(prop_path)
    print(f"  Assessing {prop_name}...", end=" ", flush=True)
    assessment = chat_with_image(prop_path, quick_prompt, show_image_path=False)
    results.append((prop_name, assessment))
    print(assessment)

print("\n\nSUMMARY TABLE:")
print(f"{'Property':<15} {'Result'}")
print("-" * 60)
for name, result in results:
    print(f"  {name:<13} {result}")


# ─────────────────────────────────────────────────────────────────
# DEMO 3: COMPARE TWO PROPERTIES SIDE BY SIDE
# ─────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 60)
print("DEMO 3: COMPARE TWO PROPERTIES — prop1 vs prop7")
print("=" * 60)
print("""
WHAT IS HAPPENING:
  We send TWO images in one message.
  Claude can see BOTH at the same time.
  We ask it to directly compare them.
  
  This is useful when you want to say:
  "Which of these two properties is safer?"
  instead of assessing them separately.
""")

print("  Sending 2 images to Claude simultaneously...")
compare_question = """
I am sending you two property satellite images.
Image 1 = first image
Image 2 = second image

Compare them side by side:
1. Which property has MORE trees close to the house?
2. Which property has BETTER road access for fire trucks?
3. Which property has MORE branches over the roof?
4. Which property has HIGHER overall fire risk?

Give your final verdict: "Property 1 is riskier" or "Property 2 is riskier" with a one-sentence reason.
"""

comparison_result = chat_with_multiple_images(
    [os.path.join(script_dir, "prop1.png"), os.path.join(script_dir, "prop7.png")],
    compare_question
)

print("\nClaude's Comparison:")
print(comparison_result)


# ─────────────────────────────────────────────────────────────────
# DEMO 4: ONE-SHOT PROMPTING WITH IMAGES
# ─────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 60)
print("DEMO 4: ONE-SHOT PROMPTING")
print("=" * 60)
print("""
CONCEPT:
  Without example: Claude uses its own judgment for the format
  With example:    Claude copies your exact format every time
  
WHAT IS HAPPENING:
  Message 1: [prop1.png] + "Here is how I want the format..."
  Message 2: [prop5.png] + "Now assess this using the same format"
  
  By showing Claude a completed example FIRST,
  every future assessment will use the exact same structure.
  This makes 10,000 assessments consistent and automatable.
""")

base64_example = load_image_as_base64(os.path.join(script_dir, "prop1.png"))
base64_target  = load_image_as_base64(os.path.join(script_dir, "prop5.png"))

print("  Sending example + target to Claude...")

one_shot_response = client.chat.completions.create(
    model=vision_model,
    messages=[
        {
            "role": "user",
            "content": [
                # EXAMPLE IMAGE (prop1 — we pretend we know it is low risk)
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64_example}"}
                },
                {
                    "type": "text",
                    "text": """This is an example of a completed fire risk assessment.
Use this EXACT format for all future assessments:

Tree Proximity:     2/10 - Trees are 30+ feet from the house
Access Routes:      1/10 - Wide paved driveway, easy emergency access  
Roof Overhang:      1/10 - No branches over the roof
Vegetation Density: 2/10 - Sparse, well-maintained lawn

OVERALL RISK:       1.5/10
RATING:             1 - Low Risk
RECOMMENDATION:     Safe to issue standard policy."""
                }
            ]
        },
        {
            "role": "assistant",
            "content": "Understood. I will use this exact format for all property assessments."
        },
        {
            "role": "user",
            "content": [
                # TARGET IMAGE (prop5 — the one we actually want assessed)
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64_target}"}
                },
                {
                    "type": "text",
                    "text": "Now assess THIS property using the exact same format as the example."
                }
            ]
        }
    ]
)

print("\nClaude's One-Shot Assessment of prop5.png:")
print(one_shot_response.choices[0].message.content)


# ─────────────────────────────────────────────────────────────────
# KEY DIFFERENCES: BOTO3 (ORIGINAL) vs GROQ (CONVERTED)
# ─────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 60)
print("KEY DIFFERENCES: ORIGINAL vs CONVERTED CODE")
print("=" * 60)
print("""
ORIGINAL (AWS Bedrock boto3):
  client = boto3.client("bedrock-runtime")
  
  add_user_message(messages, [
      {"image": {"format": "png", "source": {"bytes": image_bytes}}},
      {"text": prompt}
  ])
  
  → Sends raw bytes directly
  → Bedrock-specific "image" format

CONVERTED (Groq):
  client = Groq(api_key=...)
  
  content = [
      {"type": "image_url", 
       "image_url": {"url": "data:image/png;base64,<base64_string>"}},
      {"type": "text", "text": prompt}
  ]
  
  → Converts bytes to base64 first
  → OpenAI-compatible "image_url" format
  → "data:image/png;base64," prefix tells model it's a base64 PNG

BOTH DO THE SAME THING:
  Send image + question to Claude
  Get back a text analysis
  The only difference is the API format
""")
