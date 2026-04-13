# ============================================================
# CONCEPT: Citations — Tracing LLM Answers Back to Sources
# ============================================================
# WHAT: Teaches how to make the LLM cite its sources — every
#       fact in the answer is tagged with the page/section it
#       came from, so you can verify it's not hallucinating.
#
# TWO APPROACHES:
#   1. BEDROCK BUILT-IN (AWS only):
#      Set "citations": {"enabled": True} in the API call.
#      Claude automatically returns structured citation parts
#      with page numbers and exact quoted text.
#
#   2. PROMPT-BASED (any provider):
#      Include the document in the prompt and instruct the LLM:
#      "After every fact, write [Page X]. At the end, provide
#       a CITATIONS section with exact quotes."
#      Same result, achieved through prompt engineering.
#
# DEMOS:
#   1. Simple text citations — answer with [Page X] tags
#   2. Structured JSON citations — machine-parseable output
#      matching Bedrock's citation "parts" format
#   3. Claim verification — check if a specific fact is real
#   4. Missing info — what happens when the answer isn't in doc
#
# REAL-WORLD USE CASES:
#   Legal: which contract clause says what
#   Medical: which study supports a claim
#   Finance: which report section contains a figure
#   Research: trace conclusions to source sentences
#
# KEY BENEFIT:
#   Citations prevent hallucination — if the LLM can't cite a
#   source, it should say "Not found in document" instead of
#   making something up.
# ============================================================

import sys
import io
import os
import json
from groq import Groq

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"

# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE TEACHES:
#
# Citations = Claude tells you WHERE in the document it found
#             each piece of information.
#
# ORIGINAL CODE (AWS Bedrock only):
#   Uses the "citations": {"enabled": True} parameter
#   Claude automatically tracks sources and page numbers
#
# OUR VERSION (Groq):
#   We achieve the same result by prompting Claude to cite sources
#   Claude returns answers WITH page references and quoted text
#
# REAL WORLD USE CASES:
#   Legal: Verify which contract clause says what
#   Medical: Trace which study supports a claim
#   Research: Find the exact sentence supporting a conclusion
#   Finance: Confirm which section of a report contains a figure
# ─────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────
# ORIGINAL BEDROCK CODE (for reference — won't run without AWS)
# ─────────────────────────────────────────────────────────────────
BEDROCK_EXAMPLE = """
# This is how citations work in original AWS Bedrock code:

import boto3
client = boto3.client("bedrock-runtime", region_name="us-west-2")

with open("./earth.pdf", "rb") as f:
    file_bytes = f.read()

messages = []
add_user_message(messages, [
    {
        "document": {
            "format": "pdf",
            "name": "earth",
            "source": {"bytes": file_bytes},
            "citations": {"enabled": True}   # <-- this one line enables citations
        }
    },
    {"text": "How were Earth's atmosphere and oceans formed?"}
])

response = chat(messages)

# Response now has MULTIPLE PARTS:
# Part 1: text   = "Earth's oceans formed through..."
# Part 2: citations = [{document: "earth", page: 3, cited_text: "..."}]
# Part 3: text   = "The atmosphere formed by..."
# Part 4: citations = [{document: "earth", page: 5, cited_text: "..."}]

for part in response["parts"]:
    if part["type"] == "text":
        print(part["text"])
    elif part["type"] == "citations":
        for citation in part["citations"]:
            print(f"  SOURCE: {citation['document']}.pdf, page {citation['page']}")
            print(f"  QUOTE:  '{citation['cited_text']}'")
"""


# ─────────────────────────────────────────────────────────────────
# SIMULATED DOCUMENT (pretend this is our PDF content)
# In real life this would come from reading a PDF file
# ─────────────────────────────────────────────────────────────────

EARTH_DOCUMENT = """
[PAGE 1]
Introduction to Earth's Formation

Earth is estimated to be approximately 4.5 billion years old, formed from a
cloud of gas and dust surrounding the young Sun. The early Earth was very
different from the planet we know today, with a hostile environment shaped
by constant meteor bombardment and volcanic activity.

[PAGE 2]
Formation of the Core and Crust

As Earth formed, heavier elements like iron and nickel sank to the center,
forming the metallic core. Lighter silicate materials rose to form the mantle
and crust. This process, called differentiation, occurred approximately 4.4
billion years ago and released enormous amounts of heat.

[PAGE 3]
Formation of the Oceans

Earth's oceans formed through two primary mechanisms. First, volcanic
outgassing released water vapor trapped inside the planet. As the planet
cooled, this vapor condensed into liquid water, filling the early ocean basins.
Scientists estimate this process began approximately 4.0 billion years ago.
Second, research suggests that asteroid and comet impacts during the Late
Heavy Bombardment (4.1 to 3.8 billion years ago) delivered additional water
to Earth's surface from the outer solar system.

[PAGE 4]
Early Ocean Chemistry

The early oceans were very different from today's seas. They were likely
warmer, more acidic, and rich in dissolved minerals. The first evidence of
liquid water on Earth comes from ancient zircon crystals dated to 4.4
billion years ago found in Australia.

[PAGE 5]
Formation of the Atmosphere

Earth's original atmosphere was very different from today's. The early
atmosphere consisted mainly of hydrogen and helium, which escaped into
space because of their low mass. The second atmosphere formed through
volcanic outgassing, releasing carbon dioxide, nitrogen, water vapor, and
small amounts of other gases. Crucially, this early atmosphere contained
almost no free oxygen.

[PAGE 6]
The Role of Life in Shaping the Atmosphere

The Great Oxygenation Event, approximately 2.4 billion years ago, was
caused by photosynthetic cyanobacteria releasing oxygen as a byproduct.
This dramatically transformed Earth's atmosphere from an oxygen-poor
environment to the oxygen-rich atmosphere we have today, with oxygen
now making up approximately 21% of the atmosphere.

[PAGE 7]
The Water Cycle and Climate

Once the oceans formed, they began driving the global water cycle. Evaporation
from ocean surfaces formed clouds, which returned water to the land through
precipitation. This cycle helped regulate Earth's temperature and was
essential for the development of early life approximately 3.5 billion years ago.
"""


# ─────────────────────────────────────────────────────────────────
# CITATION PROMPT — This is the KEY
# We tell Claude to ALWAYS cite the page number and quote the text
# This achieves the same result as Bedrock's built-in citations
# ─────────────────────────────────────────────────────────────────

def ask_with_citations(document_text, question):
    """
    Ask a question about a document and get cited answers.

    HOW IT WORKS:
      We include the full document text in the prompt.
      We tell Claude to always cite [Page X] for each fact.
      Claude quotes the exact text it used from the document.
      
    This is equivalent to Bedrock's citations feature,
    achieved through prompt engineering instead.
    """
    prompt = f"""You are a research assistant that always cites sources.

Here is the document you must use to answer questions:

<document>
{document_text}
</document>

RULES YOU MUST FOLLOW:
1. Answer ONLY using information from the document above
2. After EVERY factual statement, write [Page X] to cite which page
3. At the end, provide a CITATIONS section with:
   - The page number
   - The exact quote from the document that supports each claim
4. If the document doesn't contain the answer, say "Not found in document"
5. Never make up information not in the document

Question: {question}

Format your response like this:
ANSWER:
[your answer with [Page X] citations after each fact]

CITATIONS:
[Page X]: "exact quote from the document"
[Page Y]: "exact quote from the document"
"""

    response = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


def ask_structured_citations(document_text, question):
    """
    Ask a question and get back a STRUCTURED JSON response
    with citations — just like Bedrock's citation parts format.

    Returns:
        {
            "answer": "full answer text",
            "statements": [
                {
                    "claim": "Earth's oceans formed through volcanic outgassing",
                    "page": 3,
                    "cited_text": "volcanic outgassing released water vapor..."
                },
                ...
            ]
        }
    """
    prompt = f"""You are a research assistant. Answer the question using ONLY the document below.

<document>
{document_text}
</document>

Question: {question}

Return a JSON object with this exact structure:
{{
  "answer": "complete answer to the question",
  "statements": [
    {{
      "claim": "specific factual claim from your answer",
      "page": <page number where this is found>,
      "cited_text": "exact quote from the document supporting this claim"
    }}
  ]
}}

Rules:
- Only use facts from the document
- Every claim must have a citation
- cited_text must be a real quote from the document
- Return ONLY the JSON, no other text
"""

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "```json"}
        ],
        stop=["```"]
    )

    raw = response.choices[0].message.content.strip()
    return json.loads(raw)


# ─────────────────────────────────────────────────────────────────
# DEMO 1 — Simple Citations (Text Format)
# ─────────────────────────────────────────────────────────────────

print("=" * 60)
print("DEMO 1: SIMPLE CITATIONS (Text Format)")
print("=" * 60)
print("""
WITHOUT CITATIONS:
  Claude gives an answer but you can't verify where it came from.
  Could be hallucination. No way to check.

WITH CITATIONS:
  Every fact is tagged with its page number.
  You can open the document and verify each claim.
""")

question1 = "How were Earth's atmosphere and oceans formed?"
print(f"Question: {question1}\n")
print("Claude's Cited Answer:")
print("-" * 40)
result1 = ask_with_citations(EARTH_DOCUMENT, question1)
print(result1)


# ─────────────────────────────────────────────────────────────────
# DEMO 2 — Structured Citations (JSON Format)
# Same as Bedrock's citation "parts" response structure
# ─────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 60)
print("DEMO 2: STRUCTURED CITATIONS (JSON Format)")
print("Like Bedrock's built-in citation parts response")
print("=" * 60)
print("""
Bedrock returns citations as structured data parts.
We achieve the same using JSON output format.

This is useful when you want to:
  - Display citations in a UI with clickable links
  - Verify each claim programmatically
  - Show users exactly which text was used
""")

question2 = "When did Earth's oceans form and what caused them?"
print(f"Question: {question2}\n")

result2 = ask_structured_citations(EARTH_DOCUMENT, question2)

print("ANSWER:")
print(f"  {result2['answer']}")
print("\nCITATIONS (structured like Bedrock response parts):")
for i, statement in enumerate(result2["statements"], 1):
    print(f"\n  Statement {i}:")
    print(f"    Claim:       {statement['claim']}")
    print(f"    Found on:    Page {statement['page']}")
    print(f"    Exact quote: \"{statement['cited_text']}\"")


# ─────────────────────────────────────────────────────────────────
# DEMO 3 — Verify a Specific Claim
# ─────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 60)
print("DEMO 3: VERIFY A SPECIFIC CLAIM")
print("=" * 60)
print("""
USE CASE: A user says "The atmosphere is 25% oxygen"
          But is this actually what the document says?
          
With citations we can check the exact source.
""")

question3 = "What percentage of Earth's atmosphere is oxygen today?"
print(f"Question: {question3}\n")
result3 = ask_structured_citations(EARTH_DOCUMENT, question3)

print(f"Claude's answer: {result3['answer']}")
print("\nVerification:")
for s in result3["statements"]:
    print(f"  Claim: '{s['claim']}'")
    print(f"  From page {s['page']}: \"{s['cited_text']}\"")
    print()


# ─────────────────────────────────────────────────────────────────
# DEMO 4 — What Happens When Info Is NOT in Document
# ─────────────────────────────────────────────────────────────────

print("=" * 60)
print("DEMO 4: QUESTION NOT IN DOCUMENT")
print("=" * 60)
print("""
A key benefit of citations:
If Claude cannot cite a source, it should NOT answer.
This prevents hallucination — making up facts.
""")

question4 = "What is the current temperature of Earth's core?"
print(f"Question: {question4}\n")
result4 = ask_with_citations(EARTH_DOCUMENT, question4)
print(result4)


# ─────────────────────────────────────────────────────────────────
# COMPARISON: BEDROCK vs GROQ APPROACH
# ─────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 60)
print("COMPARISON: BEDROCK vs GROQ APPROACH")
print("=" * 60)
print("""
BEDROCK (automatic citations):
  Pros:
    - Built into the API — no prompt engineering needed
    - Returns exact character positions in the PDF
    - Works with actual PDF bytes (preserves formatting)
    - More precise — tracks exact spans of text
  
  Cons:
    - Requires AWS account and Bedrock access
    - Costs money
    - Only works with Claude models on Bedrock

GROQ (prompt-based citations):
  Pros:
    - Free (within rate limits)
    - Works with any model that understands instructions
    - Flexible — you control the citation format
    - No AWS setup needed
  
  Cons:
    - Relies on prompt engineering
    - Model must follow instructions correctly
    - Cannot process actual PDF bytes (needs text extraction first)
    - Slightly less precise than built-in citations

BOTH ACHIEVE THE SAME GOAL:
  Every claim in the answer is traceable back to a source.
  Users can verify the AI did not hallucinate.
  The response is transparent and auditable.
""")
