# ============================================================
# CONCEPT: Semantic Chunking — Topic-Aware Splitting
# ============================================================
# WHAT: The most intelligent chunking strategy. Instead of
#       splitting by character count or sentence count, it
#       detects TOPIC CHANGES between adjacent sentences and
#       starts a new chunk when the topic shifts.
#
# HOW IT WORKS:
#   1. Split text into individual sentences
#   2. For each pair of adjacent sentences, ask the LLM:
#      "Are these about the same topic? YES or NO"
#   3. If YES → keep in same chunk
#   4. If NO  → start a new chunk
#
# RESULT:
#   Each chunk contains ALL sentences about ONE topic.
#   Financial sentences stay together. Competition sentences
#   stay together. Future plans stay together. Etc.
#
# COMPARISON:
#   Character: "...the company earn" | "ed $2.3 billion..."  (broken!)
#   Sentence:  2 finance + 1 risk sentence in same chunk (mixed topics)
#   Semantic:  All finance sentences in one chunk (clean topics!)
#
# TRADE-OFF:
#   Most accurate chunking but EXPENSIVE — requires one LLM call
#   per sentence pair. For 100 sentences = 99 LLM calls.
#   Use for high-value documents where retrieval quality matters.
#
# ALSO INCLUDES: Comparison of all 3 strategies on same text,
#   plus RAG queries showing how semantic chunks give better answers.
# ============================================================

from groq import Groq
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"


SAMPLE_TEXT = """
TechCorp earned $2.3 billion in revenue this year. Net income reached $340 million. Operating margin improved to 14.8 percent. We beat analyst expectations for the 8th consecutive quarter. Cash on hand is $890 million.
Competition from AWS is intensifying significantly. Microsoft Azure has been aggressively cutting prices. Google Cloud is targeting our key enterprise customers. We lost 3 major contracts to competitors this quarter.
We plan to expand into Japan and South Korea next year. A new product called CloudBase Pro launches in Q2 2025. We are hiring 800 new engineers to support growth. Target revenue is $3 billion by 2026.
Our CEO Jane Smith joined in 2015 and led the cloud transformation. The company was founded in 2005 in San Francisco. We now have 5,000 employees across 12 global offices. Our stock ticker is TCORP on NASDAQ.
"""


def split_into_sentences(text):
    """Split text into individual sentences."""
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def are_same_topic(sentence1, sentence2):
    """
    Ask Claude: are these two sentences about the same topic?

    This is the HEART of semantic chunking.
    Returns True  = same topic  = keep in same chunk
    Returns False = topic changed = start new chunk
    """
    prompt = f"""Are these two sentences discussing the same topic or subject?
Answer with ONLY "YES" or "NO".

Sentence 1: {sentence1}
Sentence 2: {sentence2}

Same topic (YES/NO):"""

    response = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=5,
        temperature=0
    )

    answer = response.choices[0].message.content.strip().upper()
    return "YES" in answer


def semantic_chunk(text, show_process=True):
    """
    SEMANTIC CHUNKING ALGORITHM:

    1. Split text into sentences
    2. Compare each sentence to the next one
    3. If same topic → keep in same chunk
    4. If topic changes → start new chunk
    """
    sentences = split_into_sentences(text)

    if show_process:
        print(f"Total sentences: {len(sentences)}")
        print("\nComparing adjacent sentences for topic changes:")

    chunks        = []
    current_chunk = [sentences[0]]

    for i in range(1, len(sentences)):
        prev_sentence = sentences[i - 1]
        curr_sentence = sentences[i]

        same_topic = are_same_topic(prev_sentence, curr_sentence)

        if show_process:
            status = "SAME TOPIC → keep together" if same_topic else "TOPIC CHANGED → start new chunk!"
            print(f"\n  [{i}] vs [{i+1}]: {status}")
            print(f"       S{i}:   '{prev_sentence[:60]}...'")
            print(f"       S{i+1}: '{curr_sentence[:60]}...'")

        if same_topic:
            current_chunk.append(curr_sentence)
        else:
            chunks.append(" ".join(current_chunk))
            current_chunk = [curr_sentence]

    chunks.append(" ".join(current_chunk))

    return chunks


def search_chunks(question, chunks):
    """Find the most relevant chunk for a question."""
    print(f"\nSearching for: '{question}'")
    best_chunk = None
    best_score = 0

    for i, chunk in enumerate(chunks):
        score_prompt = f"""Rate relevance 0-10. Reply with number only.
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

        print(f"  Chunk {i+1} score: {score}/10 — '{chunk[:60]}...'")

        if score > best_score:
            best_score = score
            best_chunk = chunk

    return best_chunk


print("="*60)
print("STEP 1: SEMANTIC CHUNKING IN ACTION")
print("="*60)

chunks = semantic_chunk(SAMPLE_TEXT, show_process=True)

print(f"\n\n{'='*60}")
print(f"RESULT: Created {len(chunks)} semantic chunks")
print("="*60)

for i, chunk in enumerate(chunks):
    word_count = len(chunk.split())
    print(f"\nChunk {i+1} ({word_count} words):")
    print(f"  '{chunk}'")


print(f"\n\n{'='*60}")
print("STEP 2: COMPARE ALL 3 STRATEGIES ON SAME TEXT")
print("="*60)

import re

def chunk_by_character(text, size=120, overlap=20):
    chunks = []
    start  = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks

def chunk_by_sentence_groups(text, n=2):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [" ".join(sentences[i:i+n]) for i in range(0, len(sentences), n)]

char_chunks = chunk_by_character(SAMPLE_TEXT, size=120, overlap=20)
sent_chunks = chunk_by_sentence_groups(SAMPLE_TEXT, n=2)
sem_chunks  = chunks

print(f"\nCharacter-based: {len(char_chunks)} chunks")
print(f"Sentence-based:  {len(sent_chunks)} chunks")
print(f"Semantic-based:  {len(sem_chunks)} chunks")

print("\n\nFirst chunk of each strategy:")
print(f"\nCharacter: '{char_chunks[0]}'")
print(f"           ↑ Notice: might cut mid-sentence!")
print(f"\nSentence:  '{sent_chunks[0]}'")
print(f"           ↑ Complete sentences but fixed size groups")
print(f"\nSemantic:  '{sem_chunks[0]}'")
print(f"           ↑ All sentences about same TOPIC grouped together!")


print(f"\n\n{'='*60}")
print("STEP 3: RAG WITH SEMANTIC CHUNKS")
print("Asking 3 different questions")
print("="*60)

questions = [
    "What are the financial results?",
    "What are the competitive risks?",
    "What are the future plans?"
]

for question in questions:
    print(f"\n{'─'*50}")
    best = search_chunks(question, sem_chunks)

    response = client.chat.completions.create(
        model=model_id,
        messages=[{
            "role": "user",
            "content": f"Answer using only this context:\n{best}\n\nQuestion: {question}"
        }]
    )

    print(f"Q: {question}")
    print(f"A: {response.choices[0].message.content[:200]}")
