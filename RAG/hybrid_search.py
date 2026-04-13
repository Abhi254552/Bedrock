# ============================================================
# CONCEPT: Hybrid Search — Semantic + BM25 (Lexical) Combined
# ============================================================
# WHAT: Demonstrates why NEITHER semantic search NOR keyword
#       search alone is sufficient, and how combining both
#       ("hybrid search") gives the best retrieval results.
#
# PART 1 — SEMANTIC SEARCH (Embeddings):
#   Converts text to vectors, finds similar meanings.
#   GOOD: "earnings" matches "revenue" (synonym understanding)
#   BAD:  "INC-2023-Q4-011" can't find the exact ID reliably
#
# PART 2 — BM25 LEXICAL SEARCH (Keyword Matching):
#   Counts word occurrences, scores rare words higher (IDF).
#   GOOD: "INC-2023-Q4-011" finds exact matches perfectly
#   BAD:  "earnings" returns 0 if only "revenue" appears
#
# PART 3 — HYBRID SEARCH (Best of Both):
#   1. Run BOTH searches
#   2. Normalize scores to 0-1 scale
#   3. Combine: hybrid = 0.5 * semantic + 0.5 * BM25
#   4. Rank by combined score
#
# INTERVIEW ANSWER:
#   "We use hybrid search — semantic embeddings for meaning-based
#    retrieval and BM25 for exact keyword matching. We normalize
#    both scores and combine with weighted averaging."
#
# BM25 KEY CONCEPT:
#   Rare words = high IDF = more important in ranking.
#   Common words ("the", "is") = low IDF = ignored.
#   This is why "INC-2023-Q4-011" gets a high score — it's rare.
# ============================================================

import sys
import io
import math
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ─────────────────────────────────────────────────────────────
# OUR DOCUMENT — split into 5 section-based chunks
# ─────────────────────────────────────────────────────────────

chunks = [
    {
        "id": 1,
        "section": "Financial Analysis",
        "text": "Revenue grew 20% this quarter. Profit margins improved significantly. Operating costs were reduced by 8%. Analyst expectations were exceeded for the third consecutive quarter."
    },
    {
        "id": 2,
        "section": "Software Engineering",
        "text": "Incident INC-2023-Q4-011 was a critical server outage. The incident INC-2023-Q4-011 affected 3 production systems for 4 hours. Root cause was a memory leak in the authentication service."
    },
    {
        "id": 3,
        "section": "Cybersecurity",
        "text": "INC-2023-Q4-011 was traced to an SQL injection attack. The security team resolved INC-2023-Q4-011 by patching the vulnerable endpoint and rotating all API keys."
    },
    {
        "id": 4,
        "section": "HR Department",
        "text": "We hired 450 new engineers this year. Employee satisfaction scores reached an all-time high. Three new offices were opened in Austin, London, and Singapore."
    },
    {
        "id": 5,
        "section": "Product Updates",
        "text": "CloudBase Pro launched in Q3 with over 10,000 signups in the first week. The mobile app received a major redesign. Customer retention improved by 15%."
    }
]

print("=" * 65)
print("OUR DOCUMENT — 5 CHUNKS")
print("=" * 65)
for c in chunks:
    print(f"\nChunk {c['id']} [{c['section']}]:")
    print(f"  '{c['text'][:70]}...'")


# ─────────────────────────────────────────────────────────────
# PART 1 — SEMANTIC SEARCH (using fake embeddings)
# ─────────────────────────────────────────────────────────────

print("\n\n" + "=" * 65)
print("PART 1: SEMANTIC SEARCH")
print("=" * 65)

print("""
HOW IT WORKS:
  1. Each chunk is converted to a vector (embedding)
  2. User question is converted to a vector
  3. Find chunks whose vector is closest to question vector
  4. Uses COSINE SIMILARITY to measure closeness

GOOD AT: Finding same meaning even with different words
BAD AT:  Finding specific codes, IDs, rare exact terms
""")

# Fake embeddings — 4 dimensions representing:
# [financial, engineering/incident, security, people/hr]
# In real life these come from Amazon Titan / OpenAI API

fake_embeddings = {
    1: np.array([0.97, 0.10, 0.05, 0.08]),   # Financial chunk
    2: np.array([0.08, 0.96, 0.45, 0.10]),   # Software/Incident chunk
    3: np.array([0.05, 0.50, 0.97, 0.08]),   # Cybersecurity chunk
    4: np.array([0.06, 0.10, 0.05, 0.98]),   # HR chunk
    5: np.array([0.45, 0.40, 0.10, 0.35]),   # Product chunk
}

def normalize(vector):
    magnitude = np.linalg.norm(vector)
    return vector / magnitude

def cosine_similarity(a, b):
    return np.dot(normalize(a), normalize(b))

def semantic_search(query_embedding, top_k=3):
    scores = []
    for chunk in chunks:
        chunk_emb = fake_embeddings[chunk["id"]]
        score = cosine_similarity(query_embedding, chunk_emb)
        scores.append((score, chunk))
    scores.sort(reverse=True)
    return scores[:top_k]

print("--- QUERY 1: 'What are the financial results?' ---")
print("(This should find the Finance chunk — same meaning, maybe different words)\n")
query1_emb = np.array([0.95, 0.08, 0.03, 0.05])  # high financial dimension
results = semantic_search(query1_emb)
for score, chunk in results:
    marker = " <-- CORRECT!" if chunk["section"] == "Financial Analysis" else ""
    print(f"  Score {score:.3f}  Chunk {chunk['id']} [{chunk['section']}]{marker}")

print("\n--- QUERY 2: 'What happened with INC-2023-Q4-011?' ---")
print("(This should find Software and Cybersecurity chunks — exact ID)\n")
query2_emb = np.array([0.05, 0.60, 0.60, 0.05])  # somewhat engineering+security
results = semantic_search(query2_emb)
for score, chunk in results:
    correct = chunk["section"] in ["Software Engineering", "Cybersecurity"]
    marker = " <-- CORRECT!" if correct else " <-- WRONG (doesn't have the ID!)"
    print(f"  Score {score:.3f}  Chunk {chunk['id']} [{chunk['section']}]{marker}")

print("""
PROBLEM EXPLAINED:
  Semantic search sees "INC-2023-Q4-011" and thinks:
  "This looks like an engineering/security incident query"
  So it finds chunks that FEEL like incident topics.
  
  But it can't distinguish between:
    - A chunk that CONTAINS the exact ID  (what we want)
    - A chunk that TALKS ABOUT incidents  (wrong result)
  
  For exact codes/IDs/names, we need keyword matching.
""")


# ─────────────────────────────────────────────────────────────
# PART 2 — BM25 LEXICAL SEARCH
# ─────────────────────────────────────────────────────────────

print("=" * 65)
print("PART 2: BM25 LEXICAL SEARCH — Step by Step")
print("=" * 65)

print("""
BM25 = Best Match 25
It's pure text matching — NO vectors, NO embeddings.

KEY IDEA:
  Rare words = more important
  Common words = less important

  Word "the"           → in ALL chunks       → score contribution: tiny
  Word "incident"      → in 2 chunks         → score contribution: medium
  Word "INC-2023-Q4-011" → in only 2 chunks  → score contribution: HIGH!
""")

class BM25:
    def __init__(self, k1=1.5, b=0.75):
        # k1: controls term frequency scaling (1.2-2.0 is typical)
        # b:  controls document length normalization (0-1, 0.75 is standard)
        self.k1 = k1
        self.b = b
        self.documents = []
        self.tokenized_docs = []
        self.doc_lengths = []
        self.avg_doc_length = 0
        self.df = {}     # document frequency: how many docs contain each word
        self.N = 0       # total number of documents

    def tokenize(self, text):
        text = text.lower()
        for char in ".,!?;:()[]{}\"'":
            text = text.replace(char, " ")
        tokens = text.split()
        stopwords = {"a", "an", "the", "is", "was", "were", "be", "been",
                     "are", "in", "on", "at", "to", "for", "of", "and",
                     "or", "but", "with", "by", "from", "this", "that",
                     "it", "its", "we", "our", "all", "an", "as"}
        return [t for t in tokens if t not in stopwords]

    def add_document(self, text):
        tokens = self.tokenize(text)
        self.documents.append(text)
        self.tokenized_docs.append(tokens)
        self.doc_lengths.append(len(tokens))
        for token in set(tokens):
            self.df[token] = self.df.get(token, 0) + 1
        self.N += 1
        self.avg_doc_length = sum(self.doc_lengths) / self.N

    def idf(self, term):
        # IDF = Inverse Document Frequency
        # Rare terms get HIGH IDF scores
        # Common terms get LOW IDF scores
        df = self.df.get(term, 0)
        if df == 0:
            return 0
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query_tokens, doc_index, show_detail=False):
        doc_tokens = self.tokenized_docs[doc_index]
        doc_len = self.doc_lengths[doc_index]
        total_score = 0

        for term in query_tokens:
            tf = doc_tokens.count(term)   # how many times term appears in doc
            if tf == 0:
                continue
            idf_score = self.idf(term)
            tf_normalized = (tf * (self.k1 + 1)) / (
                tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length)
            )
            term_score = idf_score * tf_normalized
            total_score += term_score

            if show_detail:
                df_count = self.df.get(term, 0)
                print(f"    Term '{term}':")
                print(f"      Found in {df_count}/{self.N} docs → IDF = {idf_score:.3f}  (higher = rarer)")
                print(f"      Appears {tf} time(s) in this chunk")
                print(f"      Term score contribution: {term_score:.3f}")

        return total_score

    def search(self, query, top_k=3, show_detail=False):
        query_tokens = self.tokenize(query)
        if show_detail:
            print(f"  Query tokens: {query_tokens}")
        scores = []
        for i, chunk in enumerate(chunks):
            if show_detail:
                print(f"\n  Scoring Chunk {chunk['id']} [{chunk['section']}]:")
            s = self.score(query_tokens, i, show_detail=show_detail)
            scores.append((s, chunk["id"]))
        scores.sort(reverse=True, key=lambda x: x[0])
        return [(s, next(c for c in chunks if c["id"] == cid)) for s, cid in scores[:top_k]]

bm25 = BM25()
for chunk in chunks:
    bm25.add_document(chunk["text"])

print("--- BM25 STEP BY STEP for: 'What happened with INC-2023-Q4-011?' ---\n")
results = bm25.search("What happened with INC-2023-Q4-011?", top_k=5, show_detail=True)

print("\n--- FINAL BM25 RANKING ---")
for score, chunk in results:
    correct = chunk["section"] in ["Software Engineering", "Cybersecurity"]
    marker = " <-- CORRECT!" if correct else ""
    print(f"  Score {score:.3f}  Chunk {chunk['id']} [{chunk['section']}]{marker}")

print("""
WHY BM25 WINS HERE:
  "INC-2023-Q4-011" only appears in 2 out of 5 chunks.
  IDF score is HIGH → it's a rare term.
  BM25 gives those 2 chunks a high score.
  Finance and HR chunks get 0 — term not found at all.
""")

print("--- BM25 for: 'What are the earnings?' ---\n")
print("  (The word 'earnings' does NOT appear in any chunk)")
print("  (The Finance chunk uses 'revenue' and 'profit' instead)\n")
results = bm25.search("What are the earnings?", top_k=3, show_detail=False)
for score, chunk in results:
    correct = chunk["section"] == "Financial Analysis"
    marker = " <-- CORRECT!" if correct else ""
    print(f"  Score {score:.3f}  Chunk {chunk['id']} [{chunk['section']}]{marker}")
print("""
WHY BM25 FAILS HERE:
  The word "earnings" never appears in any chunk.
  BM25 can't understand that "earnings" = "revenue" = "profit".
  Everything gets score 0 and the ranking is meaningless.
  
  This is where semantic search wins.
""")


# ─────────────────────────────────────────────────────────────
# PART 3 — HYBRID SEARCH (Best of Both)
# ─────────────────────────────────────────────────────────────

print("=" * 65)
print("PART 3: HYBRID SEARCH — Combining Both")
print("=" * 65)

print("""
STRATEGY:
  1. Run semantic search  → get similarity scores (0 to 1)
  2. Run BM25 search      → get BM25 scores (0 to ~10)
  3. Normalize both to same scale (0 to 1)
  4. Combine: hybrid_score = 0.5 * semantic + 0.5 * BM25
  5. Rank by hybrid score
  
  You can adjust the weights:
    More weight on semantic  → better for meaning-based queries
    More weight on BM25      → better for exact keyword queries
    Equal weight             → balanced for general use
""")

def normalize_scores(score_list):
    scores = [s for s, _ in score_list]
    min_s = min(scores)
    max_s = max(scores)
    if max_s == min_s:
        return [(0.5, cid) for _, cid in score_list]
    return [((s - min_s) / (max_s - min_s), cid) for s, cid in score_list]

def hybrid_search(query, query_embedding, top_k=3, semantic_weight=0.5, bm25_weight=0.5):
    sem_results_raw = []
    for chunk in chunks:
        chunk_emb = fake_embeddings[chunk["id"]]
        score = cosine_similarity(query_embedding, chunk_emb)
        sem_results_raw.append((score, chunk["id"]))
    sem_results_raw.sort(reverse=True, key=lambda x: x[0])

    bm25_results_raw = []
    query_tokens = bm25.tokenize(query)
    for i, chunk in enumerate(chunks):
        score = bm25.score(query_tokens, i)
        bm25_results_raw.append((score, chunk["id"]))
    bm25_results_raw.sort(reverse=True, key=lambda x: x[0])

    sem_normalized = normalize_scores(sem_results_raw)
    bm25_normalized = normalize_scores(bm25_results_raw)

    sem_dict  = {cid: score for score, cid in sem_normalized}
    bm25_dict = {cid: score for score, cid in bm25_normalized}

    hybrid_scores = []
    for chunk in chunks:
        cid = chunk["id"]
        sem_s  = sem_dict.get(cid, 0)
        bm25_s = bm25_dict.get(cid, 0)
        combined = semantic_weight * sem_s + bm25_weight * bm25_s
        hybrid_scores.append((combined, sem_s, bm25_s, chunk))

    hybrid_scores.sort(reverse=True)
    return hybrid_scores[:top_k]


print("=" * 65)
print("TEST 1: 'What happened with INC-2023-Q4-011?'")
print("Showing ALL 3 methods side by side")
print("=" * 65)

query = "What happened with INC-2023-Q4-011?"
query_emb = np.array([0.05, 0.60, 0.60, 0.05])

print(f"\n{'Chunk':<5} {'Section':<22} {'Semantic':>10} {'BM25':>10} {'Hybrid':>10}")
print("-" * 62)

all_semantic = []
for chunk in chunks:
    s = cosine_similarity(query_emb, fake_embeddings[chunk["id"]])
    all_semantic.append((s, chunk["id"]))
all_semantic.sort(reverse=True, key=lambda x: x[0])

all_bm25 = []
for i, chunk in enumerate(chunks):
    s = bm25.score(bm25.tokenize(query), i)
    all_bm25.append((s, chunk["id"]))
all_bm25.sort(reverse=True, key=lambda x: x[0])

hybrid_results = hybrid_search(query, query_emb, top_k=5)
hybrid_dict = {chunk["id"]: (h, s, b) for h, s, b, chunk in hybrid_results}

for chunk in chunks:
    cid = chunk["id"]
    sem_score = next(s for s, cid in all_semantic if cid == chunk["id"])
    bm25_score = next(s for s, cid in all_bm25 if cid == chunk["id"])
    hyb_score = hybrid_dict[cid][0]
    correct = chunk["section"] in ["Software Engineering", "Cybersecurity"]
    marker = " <<" if correct else "   "
    print(f"  {cid:<3} {chunk['section']:<22} {sem_score:>9.3f}  {bm25_score:>9.3f}  {hyb_score:>9.3f} {marker}")

print("\n<< = correct answer chunks")
print("""
OBSERVE:
  Semantic alone: might rank Finance chunk high (same "topic feel")
  BM25 alone:     correctly finds INC-2023-Q4-011 in only 2 chunks
  Hybrid:         BM25 score dominates → correct chunks bubble to top!
""")

print("=" * 65)
print("TEST 2: 'What are the earnings?'")
print("(Word 'earnings' not in any chunk — tests synonym handling)")
print("=" * 65)

query2 = "What are the earnings?"
query2_emb = np.array([0.95, 0.08, 0.03, 0.05])

print(f"\n{'Chunk':<5} {'Section':<22} {'Semantic':>10} {'BM25':>10} {'Hybrid':>10}")
print("-" * 62)

all_semantic2 = []
for chunk in chunks:
    s = cosine_similarity(query2_emb, fake_embeddings[chunk["id"]])
    all_semantic2.append((s, chunk["id"]))

all_bm25_2 = []
for i, chunk in enumerate(chunks):
    s = bm25.score(bm25.tokenize(query2), i)
    all_bm25_2.append((s, chunk["id"]))

hybrid_results2 = hybrid_search(query2, query2_emb, top_k=5)
hybrid_dict2 = {chunk["id"]: (h, s, b) for h, s, b, chunk in hybrid_results2}

for chunk in chunks:
    cid = chunk["id"]
    sem_score = next(s for s, cid in all_semantic2 if cid == chunk["id"])
    bm25_score = next(s for s, cid in all_bm25_2 if cid == chunk["id"])
    hyb_score = hybrid_dict2[cid][0]
    correct = chunk["section"] == "Financial Analysis"
    marker = " <<" if correct else "   "
    print(f"  {cid:<3} {chunk['section']:<22} {sem_score:>9.3f}  {bm25_score:>9.3f}  {hyb_score:>9.3f} {marker}")

print("\n<< = correct answer chunk")
print("""
OBSERVE:
  Semantic alone: correctly finds Finance chunk (revenue = earnings)
  BM25 alone:     scores 0 for everything ("earnings" not in any chunk)
  Hybrid:         Semantic score pulls Finance chunk to the top!
""")


print("=" * 65)
print("SUMMARY — When to Use What")
print("=" * 65)
print("""
SEMANTIC SEARCH:
  Use when: query uses different words than the document
  Example:  "earnings" finds "revenue" chunk  
  Fails:    specific codes, IDs, product names

BM25 LEXICAL:
  Use when: query contains specific rare terms
  Example:  "INC-2023-Q4-011" finds exact match chunks  
  Fails:    synonyms, paraphrasing, different word choice

HYBRID (recommended for production):
  Use always in real applications
  Semantic weight:  how much to trust meaning-based results
  BM25 weight:      how much to trust keyword-based results
  
  Common split: 50/50 (equal), or 70/30 (favor semantic for general chat)
  
INTERVIEW ANSWER:
  "We use hybrid search — semantic embeddings for meaning-based
   retrieval and BM25 for exact keyword matching. We normalize
   both scores to the same scale, then combine them with weighted
   averaging. This handles both synonym matching and precise
   term lookup."
""")
