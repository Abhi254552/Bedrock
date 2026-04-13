# ============================================================
# CONCEPT: Chunking Strategies — Character, Sentence, Section
# ============================================================
# WHAT: Demonstrates 3 different ways to split a document into
#       smaller pieces (chunks) for embedding and retrieval.
#
# STRATEGY 1 — CHARACTER-BASED CHUNKING:
#   Split every N characters regardless of content.
#   Simple but cuts mid-word/mid-sentence. Poor quality.
#   Use: Never in production. Only for quick prototypes.
#
# STRATEGY 2 — SENTENCE-BASED CHUNKING:
#   Group N complete sentences together.
#   Better — never cuts mid-sentence. But doesn't understand
#   document structure (may mix topics in one chunk).
#   Use: Prose, articles, unstructured text.
#
# STRATEGY 3 — SECTION-BASED CHUNKING:
#   Split on markdown headers (## Section Name).
#   Best for structured documents — each chunk = one topic.
#   Use: Documentation, reports, any structured content.
#
# OVERLAP:
#   Repeat the last N characters/sentences in the next chunk.
#   Prevents losing context at chunk boundaries.
#   Example: "...uses HS256 algorithm." appears in BOTH chunks.
#
# ALSO DEMONSTRATES:
#   - Using LLM to score chunk relevance (search_chunks)
#   - Side-by-side comparison of all 3 strategies on same query
#   - The overlap effect on context preservation
# ============================================================

from groq import Groq
import re
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"


SAMPLE_DOCUMENT = """
## Company Overview
TechCorp was founded in 2005. We are a cloud computing company.
Our CEO is Jane Smith. We have 5,000 employees worldwide.
We operate in 50 countries and serve 10,000 enterprise clients.

## Financial Results
Revenue in 2024 was $2.3 billion, up 18% from last year.
Net income reached $340 million. Operating margin is 14.8%.
We beat analyst expectations for the 8th consecutive quarter.
Cloud Services grew 35% year over year. Cash on hand is $890 million.

## Risk Factors
Cybersecurity is our biggest risk. We store sensitive data for 10,000 companies.
Competition from AWS, Azure, and Google Cloud is fierce.
New EU privacy regulations could cost us $50 million to comply with.
Key person risk: heavy dependence on CEO Jane Smith and CTO Bob Johnson.
Economic downturns could reduce enterprise IT spending significantly.

## Products
CloudBase is our flagship product for enterprise cloud management.
DataVault provides secure storage with 99.99% uptime guarantee.
AIAssist is our machine learning toolkit, launched in 2023.
SecureConnect handles VPN and security for remote workforces.
AIAssist already has 1,200 enterprise customers after just one year.

## Future Outlook
We expect 20-25% revenue growth in 2025.
Planning two AI company acquisitions for $200 million total.
Expanding into Japan and South Korea next year.
New product CloudBase Pro launches Q2 2025 with AI-native features.
Target: $3 billion revenue by 2026. Hiring 800 new engineers.
"""


def chunk_by_character(text, chunk_size=150, overlap=30):
    """
    STRATEGY 1: Cut text into equal-sized character chunks.

    chunk_size = how many characters per chunk
    overlap    = how many characters to REPEAT from previous chunk

    WHY overlap?
    Without overlap:  "...the company earn" | "ed $2.3 billion..."
                       ← "earned" is split across 2 chunks! Bad.

    With overlap:     "...the company earn" | "any earned $2.3 billion..."
                       ← "earned" appears in both chunks. Context preserved!
    """
    chunks = []
    start  = 0

    while start < len(text):
        end        = min(start + chunk_size, len(text))
        chunk_text = text[start:end]
        chunks.append(chunk_text)

        if end == len(text):
            break

        start = end - overlap

    return chunks


def chunk_by_sentence(text, sentences_per_chunk=3, overlap_sentences=1):
    """
    STRATEGY 2: Group complete sentences together.

    sentences_per_chunk = how many sentences per chunk
    overlap_sentences   = how many sentences to REPEAT in next chunk

    WHY better than character?
    Never cuts mid-sentence. Each chunk has complete thoughts.
    Overlap sentences provide context between chunks.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    start  = 0

    while start < len(sentences):
        end           = min(start + sentences_per_chunk, len(sentences))
        chunk_text    = " ".join(sentences[start:end])
        chunks.append(chunk_text)

        if end == len(sentences):
            break

        start = end - overlap_sentences

    return chunks


def chunk_by_section(text):
    """
    STRATEGY 3: Split on markdown headers (## Section Name).

    WHY best for structured documents?
    Each chunk = one complete topic/section.
    No context mixing between different topics.
    Most semantically coherent chunks.
    """
    parts  = re.split(r'\n## ', text.strip())
    chunks = []

    for part in parts:
        part = part.strip()
        if part:
            if not part.startswith('##'):
                part = '## ' + part
            chunks.append(part)

    return chunks


def search_chunks(question, chunks, top_k=2):
    """Simple search: score each chunk for relevance to the question."""
    scored = []

    for i, chunk in enumerate(chunks):
        score_prompt = f"""Rate relevance of this text to the question (0-10). Reply with number only.

Question: {question}
Text: {chunk[:200]}

Score:"""

        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": score_prompt}],
            max_tokens=5,
            temperature=0
        )

        try:
            score = float(response.choices[0].message.content.strip())
        except:
            score = 0

        scored.append({"chunk": chunk, "score": score, "index": i})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def ask_with_chunks(question, relevant_chunks):
    """Ask Claude using only the relevant chunks as context."""
    context = "\n\n---\n\n".join([c["chunk"] for c in relevant_chunks])

    response = client.chat.completions.create(
        model=model_id,
        messages=[{
            "role": "user",
            "content": f"Answer using only this context:\n\n{context}\n\nQuestion: {question}"
        }]
    )
    return response.choices[0].message.content


print("="*60)
print("DEMO 1: CHARACTER-BASED CHUNKING")
print("="*60)

char_chunks = chunk_by_character(SAMPLE_DOCUMENT, chunk_size=150, overlap=30)
print(f"Total chunks created: {len(char_chunks)}")
print("\nFirst 3 chunks:")
for i, chunk in enumerate(char_chunks[:3]):
    print(f"\nChunk {i+1} ({len(chunk)} chars):")
    print(f"  '{chunk}'")
    print(f"  ↑ Notice: might cut mid-word/mid-sentence!")


print("\n\n" + "="*60)
print("DEMO 2: SENTENCE-BASED CHUNKING")
print("="*60)

sent_chunks = chunk_by_sentence(SAMPLE_DOCUMENT, sentences_per_chunk=3, overlap_sentences=1)
print(f"Total chunks created: {len(sent_chunks)}")
print("\nFirst 3 chunks:")
for i, chunk in enumerate(sent_chunks[:3]):
    print(f"\nChunk {i+1}:")
    print(f"  '{chunk}'")
    print(f"  ↑ Notice: always complete sentences!")


print("\n\n" + "="*60)
print("DEMO 3: SECTION-BASED CHUNKING")
print("="*60)

sect_chunks = chunk_by_section(SAMPLE_DOCUMENT)
print(f"Total chunks created: {len(sect_chunks)}")
print("\nAll sections:")
for i, chunk in enumerate(sect_chunks):
    first_line = chunk.split('\n')[0]
    word_count = len(chunk.split())
    print(f"  Chunk {i+1}: {first_line} ({word_count} words)")


print("\n\n" + "="*60)
print("DEMO 4: COMPARISON — Same question, different strategies")
print("="*60)

question = "What are the main risk factors?"
print(f"Question: '{question}'\n")

print("--- CHARACTER-BASED ---")
top_char = search_chunks(question, char_chunks, top_k=2)
for c in top_char:
    print(f"  Score {c['score']}/10: '{c['chunk'][:80]}...'")
answer_char = ask_with_chunks(question, top_char)
print(f"Answer: {answer_char[:200]}")

print("\n--- SECTION-BASED ---")
top_sect = search_chunks(question, sect_chunks, top_k=2)
for c in top_sect:
    first_line = c['chunk'].split('\n')[0]
    print(f"  Score {c['score']}/10: Section '{first_line}'")
answer_sect = ask_with_chunks(question, top_sect)
print(f"Answer: {answer_sect[:200]}")


print("\n\n" + "="*60)
print("DEMO 5: THE OVERLAP EFFECT")
print("="*60)

text = "Revenue was $2.3 billion. This exceeded analyst expectations. Growth rate was 18 percent."

print("WITHOUT overlap (chunk_size=50, overlap=0):")
chunks_no_overlap = chunk_by_character(text, chunk_size=50, overlap=0)
for i, c in enumerate(chunks_no_overlap):
    print(f"  Chunk {i+1}: '{c}'")

print("\nWITH overlap (chunk_size=50, overlap=15):")
chunks_with_overlap = chunk_by_character(text, chunk_size=50, overlap=15)
for i, c in enumerate(chunks_with_overlap):
    print(f"  Chunk {i+1}: '{c}'")
print("  ↑ Overlapping text ensures context is never lost at boundaries!")


print("\n\n" + "="*60)
print("STRATEGY COMPARISON SUMMARY")
print("="*60)
print(f"""
Strategy        Chunks   Best For            Weakness
──────────────  ──────   ──────────────────  ──────────────────────
Character       {len(char_chunks):6}   Any document        Cuts mid-sentence
Sentence        {len(sent_chunks):6}   Prose/articles      Struggles with code
Section         {len(sect_chunks):6}   Structured docs     Needs headers
""")
