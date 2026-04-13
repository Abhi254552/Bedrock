# ============================================================
# CONCEPT: Complete RAG Pipeline (Retrieval-Augmented Generation)
# ============================================================
# WHAT: A full end-to-end RAG system that:
#       1. CHUNKS a large document into sections
#       2. RETRIEVES the most relevant chunks for a question
#       3. GENERATES an answer using only those chunks as context
#
# THE 3 STEPS OF RAG:
#   STEP 1 — CHUNKING:
#     Split document by "=== SECTION ===" headers.
#     Each chunk = one complete section (overview, financials, etc.)
#
#   STEP 2 — RETRIEVAL:
#     For each question, score every chunk's relevance (0-10)
#     using the LLM. Return the top-k most relevant chunks.
#     (In production, this uses embeddings + vector DB for speed.)
#
#   STEP 3 — GENERATION:
#     Build a prompt with ONLY the relevant chunks as context.
#     Tell the LLM: "Answer using ONLY this context."
#     This prevents hallucination — if it's not in the chunks,
#     the LLM says "I don't have that information."
#
# WHY RAG?
#   - Documents too large for LLM context window
#   - Smaller focused context = better, cheaper answers
#   - Traceable: you know WHICH chunk the answer came from
#   - Token savings: shown in the output (often 60-80% fewer tokens)
#
# THIS IS THE PATTERN used by Bedrock Knowledge Bases, LangChain
# RAG chains, and every production document Q&A system.
# ============================================================

from groq import Groq
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
model_id = "llama-3.3-70b-versatile"


LARGE_DOCUMENT = """
ANNUAL REPORT 2024 - TECHCORP INC.

=== SECTION 1: COMPANY OVERVIEW ===
TechCorp Inc. was founded in 2005 in San Francisco, California.
We are a leading provider of cloud computing solutions for enterprise clients.
Our headquarters employs 5,000 people across 12 global offices.
The company went public in 2018 on the NASDAQ under the ticker TCORP.
Our CEO is Jane Smith, who joined in 2015 and led the company's cloud transformation.
We serve over 10,000 enterprise customers in 50 countries.

=== SECTION 2: FINANCIAL RESULTS ===
Total Revenue 2024: $2.3 billion (up 18% from 2023)
Net Income 2024: $340 million (up 22% from 2023)
Operating Margin: 14.8%
Cash and Equivalents: $890 million
Total Debt: $450 million
Earnings Per Share: $3.42
We beat analyst expectations for the 8th consecutive quarter.
Cloud Services segment grew 35% year over year.
Enterprise contracts increased from 8,200 to 10,000 customers.

=== SECTION 3: RISK FACTORS ===
1. CYBERSECURITY RISKS: We store sensitive data for 10,000+ enterprises.
   A major breach could result in significant financial and reputational damage.
   We spent $120 million on security in 2024 but risks remain.

2. COMPETITION RISK: Amazon AWS, Microsoft Azure, and Google Cloud
   all compete directly with our products. They have significantly more resources.
   Price wars could compress our margins.

3. REGULATORY RISK: New data privacy laws in the EU and US could require
   expensive compliance changes. GDPR fines alone could reach 4% of revenue.

4. KEY PERSON RISK: Heavy dependence on CEO Jane Smith and CTO Bob Johnson.
   Loss of either could negatively impact strategy and investor confidence.

5. ECONOMIC RISK: Enterprise IT spending is cyclical. A recession could
   cause customers to cut cloud budgets significantly.

=== SECTION 4: PRODUCTS AND SERVICES ===
CloudBase Platform: Our flagship product for enterprise cloud management.
DataVault: Secure data storage solution with 99.99% uptime guarantee.
AIAssist: Machine learning tools for business intelligence.
SecureConnect: VPN and security solution for remote workforces.
CloudBase costs $50,000-$500,000 per year depending on enterprise size.
DataVault has 2.5 petabytes of customer data under management.
AIAssist launched in 2023 and already has 1,200 enterprise customers.

=== SECTION 5: FUTURE OUTLOOK ===
We expect revenue growth of 20-25% in 2025.
Planning to acquire two smaller companies in the AI space for $200 million total.
Expanding into Asian markets, specifically Japan and South Korea.
New product CloudBase Pro launching Q2 2025 with AI-native features.
Hiring 800 new engineers in 2025 to support growth.
Target: $3 billion in revenue by 2026.
"""


def chunk_document(document, chunk_size=200):
    """
    STEP 1: CHUNKING
    Splits the document into smaller pieces.
    Each chunk = one manageable section.

    Simple strategy: split by === SECTION === headers
    """
    chunks = []
    sections = document.split("===")

    for i in range(0, len(sections) - 1, 2):
        if i + 1 < len(sections):
            header  = sections[i].strip()
            content = sections[i + 1].strip() if i + 1 < len(sections) else ""

            if header and content:
                chunk_text = f"{header}\n{content}"
                chunks.append({
                    "id":      len(chunks),
                    "header":  header,
                    "content": chunk_text
                })

    return chunks


def find_relevant_chunks(question, chunks, top_k=2):
    """
    STEP 2: RETRIEVAL
    Finds which chunks are most relevant to the question.

    Simple strategy: use Claude to score each chunk's relevance.
    In production: use embeddings + vector database (faster).

    Returns top_k most relevant chunks.
    """
    scored_chunks = []

    for chunk in chunks:
        score_prompt = f"""
Rate how relevant this text chunk is to answering the question.
Reply with ONLY a number from 0-10. Nothing else.

Question: {question}

Chunk: {chunk["content"][:300]}

Relevance score (0-10):"""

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

        scored_chunks.append({**chunk, "score": score})
        print(f"  Chunk '{chunk['header']}': score {score}/10")

    scored_chunks.sort(key=lambda x: x["score"], reverse=True)
    return scored_chunks[:top_k]


def answer_with_rag(question, chunks):
    """
    STEP 3: GENERATION
    Sends only the relevant chunks to Claude.
    Claude answers based on focused, relevant context.
    """
    print(f"\n{'='*55}")
    print(f"QUESTION: {question}")
    print(f"{'='*55}")

    print("\nSTEP 1 — Finding relevant chunks...")
    relevant_chunks = find_relevant_chunks(question, chunks)

    print(f"\nSTEP 2 — Selected top {len(relevant_chunks)} relevant chunks:")
    for c in relevant_chunks:
        print(f"  ✅ '{c['header']}' (score: {c['score']}/10)")

    context = "\n\n---\n\n".join([c["content"] for c in relevant_chunks])

    total_doc_tokens  = len(LARGE_DOCUMENT.split()) * 1.3
    context_tokens    = len(context.split()) * 1.3
    savings           = (1 - context_tokens / total_doc_tokens) * 100

    print(f"\nSTEP 3 — Token comparison:")
    print(f"  Full document: ~{int(total_doc_tokens):,} tokens")
    print(f"  RAG context:   ~{int(context_tokens):,} tokens")
    print(f"  Savings:       {savings:.0f}% fewer tokens! 💰")

    rag_prompt = f"""Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I don't have that information."

Context:
{context}

Question: {question}

Answer:"""

    print("\nSTEP 4 — Asking Claude with focused context...")
    response = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": rag_prompt}]
    )

    answer = response.choices[0].message.content
    print(f"\nANSWER: {answer}")
    return answer


print("Chunking document...")
chunks = chunk_document(LARGE_DOCUMENT)
print(f"Created {len(chunks)} chunks:")
for c in chunks:
    print(f"  Chunk {c['id']}: {c['header']}")


print("\n\n" + "="*55)
print("RAG DEMO — Asking 4 different questions")
print("Watch which chunks get selected each time!")
print("="*55)

answer_with_rag("What are the main risk factors for this company?", chunks)

print("\n\n" + "-"*55)
answer_with_rag("How much revenue did the company make in 2024?", chunks)

print("\n\n" + "-"*55)
answer_with_rag("What products does the company sell?", chunks)

print("\n\n" + "-"*55)
answer_with_rag("What are the company's plans for 2025?", chunks)
