# ============================================================
# CONCEPT: Embeddings, Cosine Similarity & RAG Pipeline
# ============================================================
# WHAT: Teaches the mathematical foundation of semantic search:
#       how text is converted to vectors (embeddings), how we
#       measure similarity between vectors, and how this powers
#       the Retrieval-Augmented Generation (RAG) pattern.
#
# PART 1 — WHAT IS AN EMBEDDING?
#   A list of numbers representing the MEANING of text.
#   Example: [0.97, 0.34] might mean [97% medical, 34% software].
#   Real models use 1024+ dimensions (not human-interpretable).
#
# PART 2 — NORMALIZATION
#   Scale all vectors to length=1.0 so we compare DIRECTION only.
#   Without this, longer texts would have artificially larger vectors.
#
# PART 3 — COSINE SIMILARITY
#   Measures the angle between two vectors.
#   +1.0 = identical meaning, 0.0 = unrelated, -1.0 = opposite.
#   Formula: similarity = dot(A,B) / (||A|| * ||B||)
#
# PART 4 — WHY 1024 DIMENSIONS?
#   More dimensions = more nuances captured.
#   Individual numbers mean nothing; only full-vector comparison works.
#
# PART 5 — COMPLETE RAG PIPELINE
#   1. Chunk document → 2. Embed chunks → 3. Store in vector DB
#   4. Embed user query → 5. Find nearest chunk → 6. Send to LLM
#
# THIS IS THE CORE OF EVERY RAG SYSTEM.
# ============================================================

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import os
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"

print("=" * 65)
print("PART 1: WHAT IS AN EMBEDDING? (USING 2D FAKE MODEL)")
print("=" * 65)

print("""
IMAGINE we have a tiny embedding model that only outputs 2 numbers:
  Number 1 = "how much this text is about MEDICINE"
  Number 2 = "how much this text is about SOFTWARE"

(In real life, we have 1024 numbers and we don't know what each one means)
""")

chunk1 = "This year saw significant strides in our understanding of XDR-47, a bug we have not seen before."
chunk2 = "This division dedicated significant effort to studying various infection vectors in our distributed systems."

embedding_chunk1 = np.array([0.97, 0.34])
embedding_chunk2 = np.array([0.30, 0.97])

print(f"Text 1 (Medical):   '{chunk1[:60]}...'")
print(f"Raw Embedding:       [{embedding_chunk1[0]}, {embedding_chunk1[1]}]")
print(f"  * Score 0.97 = VERY medical (talks about disease, bug)")
print(f"  * Score 0.34 = SOMEWHAT software (word 'bug' is software too)")

print()
print(f"Text 2 (Software):  '{chunk2[:60]}...'")
print(f"Raw Embedding:       [{embedding_chunk2[0]}, {embedding_chunk2[1]}]")
print(f"  * Score 0.30 = SOMEWHAT medical ('infection vectors' sounds medical)")
print(f"  * Score 0.97 = VERY software (distributed systems, engineering)")


print("\n" + "=" * 65)
print("PART 2: NORMALIZATION — WHY WE SCALE THE VECTORS")
print("=" * 65)

print("""
PROBLEM: Two texts might have the same meaning but different lengths.
  Short: "dog happy"    ==> [0.5, 0.1]     (magnitude = 0.51)
  Long:  "the dog is very happy today"   ==> [2.5, 0.5]  (magnitude = 2.55)
  
They mean the same thing but numbers are completely different sizes!

SOLUTION: Normalize = shrink/grow every vector so its LENGTH = exactly 1.0
This way we only compare DIRECTION, not size.
""")

def normalize(vector):
    magnitude = np.linalg.norm(vector)
    return vector / magnitude

norm1 = normalize(embedding_chunk1)
norm2 = normalize(embedding_chunk2)

print(f"Before normalization:  chunk1 = {embedding_chunk1}")
magnitude1 = np.linalg.norm(embedding_chunk1)
print(f"  Magnitude (length) = sqrt({embedding_chunk1[0]}² + {embedding_chunk1[1]}²) = {magnitude1:.4f}")
print(f"After normalization:   chunk1 = [{norm1[0]:.3f}, {norm1[1]:.3f}]")
print(f"  New magnitude = {np.linalg.norm(norm1):.4f}  ← always exactly 1.0!")

print()
print(f"Before normalization:  chunk2 = {embedding_chunk2}")
magnitude2 = np.linalg.norm(embedding_chunk2)
print(f"  Magnitude = {magnitude2:.4f}")
print(f"After normalization:   chunk2 = [{norm2[0]:.3f}, {norm2[1]:.3f}]")


print("\n" + "=" * 65)
print("PART 3: COSINE SIMILARITY — HOW WE MEASURE 'CLOSENESS'")
print("=" * 65)

print("""
When a user asks a question, we convert it to an embedding too.
Then we ask: which stored chunk is CLOSEST to the question?

We use COSINE SIMILARITY — it measures the ANGLE between two vectors.

  Formula:  similarity = (A · B) / (||A|| × ||B||)
  
  Where:
    A · B  = dot product = multiply matching positions and sum them
    ||A||  = magnitude of vector A
    
  Result:
    +1.0  = identical direction = same meaning
     0.0  = perpendicular       = completely unrelated
    -1.0  = opposite directions = opposite meaning
""")

user_query = "What did the software engineering department do this year?"
embedding_query = np.array([0.10, 0.89])
norm_query = normalize(embedding_query)

print(f"User Question: '{user_query}'")
print(f"Query Embedding (raw):        [{embedding_query[0]}, {embedding_query[1]}]")
print(f"Query Embedding (normalized): [{norm_query[0]:.3f}, {norm_query[1]:.3f}]")
print(f"  * 0.10 = not very medical")
print(f"  * 0.89 = very much software engineering")

def cosine_similarity(vec_a, vec_b):
    dot_product = np.dot(vec_a, vec_b)
    magnitude_a = np.linalg.norm(vec_a)
    magnitude_b = np.linalg.norm(vec_b)
    return dot_product / (magnitude_a * magnitude_b)

sim_with_chunk1 = cosine_similarity(embedding_query, embedding_chunk1)
sim_with_chunk2 = cosine_similarity(embedding_query, embedding_chunk2)

print(f"\nComparing query to each chunk:")
print(f"  Query vs Medical chunk:  similarity = {sim_with_chunk1:.4f}  (low, different topics)")
print(f"  Query vs Software chunk: similarity = {sim_with_chunk2:.4f}  (high, same topic!)")
print()

if sim_with_chunk2 > sim_with_chunk1:
    print(f"WINNER: Software Engineering chunk (similarity {sim_with_chunk2:.3f} > {sim_with_chunk1:.3f})")
    best_chunk = chunk2
else:
    print(f"WINNER: Medical chunk (similarity {sim_with_chunk1:.3f} > {sim_with_chunk2:.3f})")
    best_chunk = chunk1


print("\n" + "=" * 65)
print("PART 4: THE REAL EMBEDDING SIZE — WHY 1024 NUMBERS?")
print("=" * 65)

print("""
Our example used 2 numbers (medical score, software score).
Real models use hundreds or thousands of numbers.

WHY MORE NUMBERS = BETTER:
  2 dimensions:    Can only capture 2 qualities (very limited!)
  10 dimensions:   Can capture 10 qualities
  768 dimensions:  Can capture 768 different qualities
  1024 dimensions: Can capture 1024 different qualities

Think of it like describing a person:
  2D:    tall=0.8, smart=0.6          (very basic, misses a lot)
  5D:    tall=0.8, smart=0.6, funny=0.3, kind=0.9, sporty=0.2
  1024D: 1024 different qualities captured!

COMMON SIZES IN REAL MODELS:
  Model                    Dimensions    Notes
  ──────────────────────────────────────────────────────
  all-MiniLM-L6-v2            384       Small & fast
  BERT-base                   768       Very common
  Amazon Titan Embed v2      1024       What course uses
  OpenAI text-ada-002        1536       Very popular
  OpenAI text-3-large        3072       Best quality

THE KEY INSIGHT:
  You CANNOT read individual numbers.
  You can only COMPARE two full vectors.
  
  np.array([0.82, -0.13, 0.45, ...])  ← this one number means NOTHING
  BUT when you compare two full vectors → you get meaningful similarity!
""")


print("=" * 65)
print("PART 5: COMPLETE RAG PIPELINE IN CODE")
print("=" * 65)

print("\nSTEP 1: Our document chunks (pretend these came from a PDF)")
chunks = [
    "This year saw significant strides in our understanding of XDR-47, a bug we have not seen before.",
    "This division dedicated significant effort to studying various infection vectors in our distributed systems.",
    "The finance team reported a 23% increase in quarterly revenue, exceeding analyst expectations.",
    "Our HR department hired 450 new employees, focusing on AI and machine learning talent."
]

print(f"  Total chunks: {len(chunks)}")
for i, c in enumerate(chunks):
    print(f"  Chunk {i+1}: '{c[:55]}...'")

print("\nSTEP 2: Generate fake embeddings (in real life, use embedding model API)")
print("  In real life: call Amazon Titan / OpenAI embeddings API for each chunk")
print("  For learning: we manually create representative embeddings")

fake_embeddings = [
    np.array([0.97, 0.34, 0.10, 0.05]),
    np.array([0.30, 0.97, 0.15, 0.08]),
    np.array([0.05, 0.10, 0.98, 0.20]),
    np.array([0.08, 0.12, 0.15, 0.97]),
]

dimension_labels = ["medical", "software", "finance", "hr"]

for i, (chunk, emb) in enumerate(zip(chunks, fake_embeddings)):
    norm_emb = normalize(emb)
    print(f"\n  Chunk {i+1} embedding:")
    for j, (val, label) in enumerate(zip(norm_emb, dimension_labels)):
        bar = "█" * int(abs(val) * 20)
        print(f"    [{j}] {label:10s}: {val:+.3f}  {bar}")

print("\nSTEP 3: Store embeddings in 'vector database'")
print("  (In real life: use Pinecone, Weaviate, ChromaDB, pgvector)")
print("  (For learning: we just use a Python list)")

vector_db = list(zip(chunks, [normalize(e) for e in fake_embeddings]))
print(f"  Stored {len(vector_db)} chunk-embedding pairs")

print("\nSTEP 4: User asks a question")
user_question = "What did the software engineering department do this year?"
print(f"  Question: '{user_question}'")

print("\nSTEP 5: Embed the user's question (same model as the chunks!)")
query_embedding = normalize(np.array([0.10, 0.89, 0.05, 0.03]))
print(f"  Query embedding: {[f'{v:.3f}' for v in query_embedding]}")

print("\nSTEP 6: Find most similar chunk using cosine similarity")
results = []
for chunk, chunk_emb in vector_db:
    sim = cosine_similarity(query_embedding, chunk_emb)
    results.append((sim, chunk))

results.sort(reverse=True)
print()
for sim, chunk in results:
    marker = " <-- BEST MATCH!" if sim == results[0][0] else ""
    print(f"  Similarity {sim:.4f}: '{chunk[:50]}...'{marker}")

best_chunk = results[0][1]

print("\nSTEP 7: Build prompt and send to LLM")
rag_prompt = f"""Use ONLY the context below to answer the question.

Context:
{best_chunk}

Question: {user_question}"""

print(f"  Sending prompt to LLM...")
response = client.chat.completions.create(
    model=model_id,
    messages=[{"role": "user", "content": rag_prompt}]
)

print(f"\nFINAL ANSWER:")
print(f"  {response.choices[0].message.content}")


print("\n" + "=" * 65)
print("PART 6: INTERVIEW CHEAT SHEET")
print("=" * 65)

print("""
Q: What is an embedding?
A: A list of numbers (e.g. 1024) that represents the MEANING of text.
   Similar meanings → similar numbers. Computed by a neural network.

Q: What does each number in an embedding represent?
A: We don't know exactly. The model learns patterns during training.
   Individual numbers mean nothing. The whole vector represents meaning.

Q: Why normalize embeddings?
A: So that long texts and short texts with the same meaning
   produce comparable vectors. Removes length bias.

Q: How does RAG find the right chunk?
A: Cosine similarity. Measures the angle between two vectors.
   Score of 1.0 = same direction = same meaning.
   Score of 0.0 = perpendicular = unrelated.

Q: Why 1024 dimensions?
A: More dimensions = more nuances captured.
   Model creators pick the size that best balances accuracy vs speed.
   You can't change it — it's fixed per model.

Q: What is a vector database?
A: A database optimized for storing & searching embeddings.
   Regular DB: finds rows where name='John'
   Vector DB:  finds rows where embedding is SIMILAR to a query embedding
   Examples: Pinecone, Weaviate, ChromaDB, pgvector (Postgres)

Q: Why use RAG instead of sending the whole document?
A: - Documents can be too large to fit in context window
   - Smaller focused prompts = faster + cheaper
   - Claude performs better with focused context, not 500 pages
""")
