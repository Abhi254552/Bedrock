# Complete Workflow: Building a GenAI Agent on Top of an Internal Framework Using Amazon Bedrock

> **Use Case:** You have an internal framework (with docs, code, version history). You want to build an intelligent agent so new engineers can ask questions and understand the framework instantly.

---

## The Big Picture — End to End

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        FULL PIPELINE OVERVIEW                          │
│                                                                        │
│  PHASE 1: DATA PREPARATION                                            │
│  ┌──────────┐   ┌──────────────┐   ┌──────────┐   ┌──────────────┐   │
│  │ Raw Docs │──▶│ Convert to   │──▶│ Chunking │──▶│ Embeddings   │   │
│  │ PDF/DOCX │   │ Text/Markdown│   │ Strategy │   │ (Vectorize)  │   │
│  │ Code/MD  │   └──────────────┘   └──────────┘   └──────┬───────┘   │
│  └──────────┘                                             │           │
│                                                           ▼           │
│  PHASE 2: STORAGE                              ┌──────────────────┐   │
│                                                 │   Vector Store   │   │
│                                                 │  (OpenSearch /   │   │
│                                                 │   Pinecone/FAISS)│   │
│                                                 └────────┬─────────┘   │
│                                                          │             │
│  PHASE 3: RETRIEVAL + GENERATION (RAG)                   │             │
│  ┌───────────┐   ┌──────────┐   ┌──────────┐           │             │
│  │User Query │──▶│  Embed   │──▶│ Semantic │◀──────────┘             │
│  │           │   │  Query   │   │  Search  │                          │
│  └───────────┘   └──────────┘   └────┬─────┘                          │
│                                      │                                 │
│                                      ▼                                 │
│                               ┌──────────────┐   ┌────────────────┐   │
│                               │Build Prompt  │──▶│  Bedrock LLM   │   │
│                               │with Context  │   │  (Claude 3.5)  │   │
│                               └──────────────┘   └───────┬────────┘   │
│                                                          │             │
│  PHASE 4: AGENT LAYER                                    ▼             │
│  ┌──────────────────────────────────────────────────────────────┐      │
│  │  Bedrock Agent (Orchestrates everything + Action Groups)     │      │
│  │  - Decides when to search docs vs code vs version history    │      │
│  │  - Calls Lambda for live operations                          │      │
│  │  - Applies Guardrails                                        │      │
│  └──────────────────────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## PHASE 1: DATA PREPARATION

### Step 1.1 — Inventory Your Source Data

First, identify **ALL** the knowledge sources for your framework:

```
Source Data Types:
├── Documentation (PDF, DOCX, Confluence pages)
├── Source Code (Python, Java, YAML configs)
├── README files (Markdown)
├── API Specs (OpenAPI/Swagger JSON/YAML)
├── Architecture Diagrams (images with descriptions)
├── Version History / Changelogs (CHANGELOG.md, Git logs)
├── Internal Wiki pages (HTML)
└── Runbooks / Troubleshooting guides (PDF/DOCX)
```

> **Why this step matters:** If you miss a data source, the agent won't know about it. Garbage in = garbage out.

---

### Step 1.2 — Document Conversion (Raw → Clean Text/Markdown)

Every document must be converted into plain text or markdown because **embedding models only understand text**, not PDFs or Word binary formats.

```python
# document_converter.py
import pypdf
import mammoth
import markdownify
from bs4 import BeautifulSoup
import json
import os

class DocumentConverter:
    """Converts various file formats to clean markdown text"""
    
    def convert(self, file_path: str) -> str:
        ext = os.path.splitext(file_path)[1].lower()
        
        converters = {
            ".pdf": self._convert_pdf,
            ".docx": self._convert_docx,
            ".html": self._convert_html,
            ".py": self._convert_code,
            ".java": self._convert_code,
            ".yaml": self._convert_code,
            ".yml": self._convert_code,
            ".json": self._convert_json,
            ".md": self._convert_markdown,
            ".txt": self._convert_text,
        }
        
        converter = converters.get(ext)
        if not converter:
            raise ValueError(f"Unsupported format: {ext}")
        
        return converter(file_path)
    
    def _convert_pdf(self, path: str) -> str:
        reader = pypdf.PdfReader(path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            pages.append(f"## Page {i+1}\n\n{text}")
        return "\n\n".join(pages)
    
    def _convert_docx(self, path: str) -> str:
        with open(path, "rb") as f:
            result = mammoth.convert_to_markdown(f)
            return result.value
    
    def _convert_html(self, path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            html = f.read()
        return markdownify.markdownify(html)
    
    def _convert_code(self, path: str) -> str:
        """Wrap source code with metadata for context"""
        with open(path, "r", encoding="utf-8") as f:
            code = f.read()
        
        language = os.path.splitext(path)[1].replace(".", "")
        filename = os.path.basename(path)
        
        return (
            f"# Source Code: {filename}\n"
            f"**File Path:** `{path}`\n"
            f"**Language:** {language}\n\n"
            f"```{language}\n{code}\n```"
        )
    
    def _convert_json(self, path: str) -> str:
        with open(path, "r") as f:
            data = json.load(f)
        return f"# JSON File: {os.path.basename(path)}\n\n```json\n{json.dumps(data, indent=2)}\n```"
    
    def _convert_markdown(self, path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    
    def _convert_text(self, path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
```

#### Why Markdown?

| Format | Why Not? |
|---|---|
| Raw PDF binary | Embedding models can't read binary |
| HTML | Tags add noise, reduce embedding quality |
| Plain text | Loses structure (headings, lists, code blocks) |
| **Markdown** | **Clean text + preserves structure + lightweight** |

---

### Step 1.3 — Metadata Extraction

Attach metadata to each document. This enables **filtering during search** (e.g., "search only in API docs" or "search version 2.x docs").

```python
# metadata_extractor.py
import os
from datetime import datetime

def extract_metadata(file_path: str) -> dict:
    """Extract metadata that will be stored alongside embeddings"""
    
    filename = os.path.basename(file_path)
    ext = os.path.splitext(file_path)[1]
    
    # Determine document category from folder structure
    path_parts = file_path.replace("\\", "/").split("/")
    
    # Detect type
    doc_type = "general"
    if "api" in file_path.lower():
        doc_type = "api_reference"
    elif "guide" in file_path.lower() or "tutorial" in file_path.lower():
        doc_type = "tutorial"
    elif ext in [".py", ".java", ".js", ".ts"]:
        doc_type = "source_code"
    elif "changelog" in file_path.lower() or "version" in file_path.lower():
        doc_type = "version_history"
    elif "runbook" in file_path.lower():
        doc_type = "runbook"
    
    return {
        "source_file": filename,
        "file_path": file_path,
        "doc_type": doc_type,
        "file_extension": ext,
        "last_modified": datetime.fromtimestamp(
            os.path.getmtime(file_path)
        ).isoformat(),
        "framework_version": detect_version(file_path),
    }

def detect_version(file_path: str) -> str:
    """Detect framework version from path or content"""
    if "v2" in file_path or "2.0" in file_path:
        return "2.0"
    elif "v1" in file_path or "1.0" in file_path:
        return "1.0"
    return "latest"
```

> **Why metadata?** Without it, you'd search ALL docs for every query. With metadata, you can filter:
> - `"How does auth work in v2?"` → filter `framework_version=2.0`
> - `"Show me the code for data pipeline"` → filter `doc_type=source_code`

---

### Step 1.4 — Chunking Strategy *(CRITICAL STEP)*

> This is the **most important step** and the most common source of poor results.

#### Why Chunking?

```
Problem:
  A 50-page PDF = ~25,000 tokens
  Embedding models have limits (~8,192 tokens for Titan)
  LLMs have context limits
  Searching a huge doc = vague, noisy results

Solution:
  Split into small, meaningful pieces (chunks)
  Each chunk = one focused topic
  Search returns PRECISE, relevant chunks
```

#### Chunking Strategies Compared

```
STRATEGY 1: Fixed-Size Chunking (Simple but Dumb)
──────────────────────────────────────────────────
Split every 500 characters regardless of content.
"The authentication module handles..." [CUT]
"...user sessions. It uses JWT tokens..." [CUT]
Problem: Cuts mid-sentence, mid-paragraph.
         Loses context. Breaks meaning.
When to use: Never for production. Only for quick prototypes.

STRATEGY 2: Recursive Character Splitting (Better)
──────────────────────────────────────────────────
Split by: paragraph → sentence → word (recursive fallback)
[Chunk 1: Full paragraph about auth]
[Chunk 2: Full paragraph about sessions]
Better! But still doesn't understand document structure.

STRATEGY 3: Semantic / Structure-Aware Chunking (BEST) ★
──────────────────────────────────────────────────────
Split by document structure: headings, sections, functions.
[Chunk 1: "## Authentication" — entire section]
[Chunk 2: "## Session Management" — entire section]
[Chunk 3: "class AuthService" — entire class]
Preserves meaning. Each chunk = one complete topic.
```

#### Implementation — Semantic Chunking

```python
# chunker.py
import re
from typing import List

class SemanticChunker:
    """Structure-aware chunking that respects document boundaries"""
    
    def __init__(self, max_chunk_size=1000, overlap=150):
        self.max_chunk_size = max_chunk_size  # in characters
        self.overlap = overlap  # overlap between chunks
    
    def chunk_markdown(self, text: str, metadata: dict) -> List[dict]:
        """Split markdown by headings, then by paragraphs if still too large"""
        
        # Split by headings (##, ###, etc.)
        sections = re.split(r'\n(#{1,4}\s+.+)\n', text)
        
        chunks = []
        current_heading = "Introduction"
        
        for i, section in enumerate(sections):
            if re.match(r'^#{1,4}\s+', section):
                current_heading = section.strip('# \n')
                continue
            
            if len(section.strip()) == 0:
                continue
            
            # If section fits in one chunk
            if len(section) <= self.max_chunk_size:
                chunks.append({
                    "content": f"## {current_heading}\n\n{section.strip()}",
                    "metadata": {
                        **metadata,
                        "section_heading": current_heading,
                        "chunk_index": len(chunks),
                    }
                })
            else:
                # Section too large — split by paragraphs with overlap
                sub_chunks = self._split_with_overlap(
                    section, current_heading, metadata, len(chunks)
                )
                chunks.extend(sub_chunks)
        
        return chunks
    
    def chunk_code(self, text: str, metadata: dict) -> List[dict]:
        """Split code by classes and functions"""
        
        # Split Python code by class/function definitions
        pattern = r'\n((?:class |def |async def )\w+[^:]*:)'
        parts = re.split(pattern, text)
        
        chunks = []
        current_def = "module_level"
        
        for part in parts:
            if re.match(r'^(class |def |async def )', part.strip()):
                current_def = part.strip().rstrip(':')
                continue
            
            if len(part.strip()) == 0:
                continue
            
            content = f"{current_def}:\n{part.strip()}"
            chunks.append({
                "content": content,
                "metadata": {
                    **metadata,
                    "code_element": current_def,
                    "chunk_index": len(chunks),
                }
            })
        
        return chunks
    
    def _split_with_overlap(self, text, heading, metadata, start_idx):
        """Split text into overlapping chunks by paragraph"""
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            if len(current_chunk) + len(para) > self.max_chunk_size:
                if current_chunk:
                    chunks.append({
                        "content": f"## {heading}\n\n{current_chunk.strip()}",
                        "metadata": {
                            **metadata,
                            "section_heading": heading,
                            "chunk_index": start_idx + len(chunks),
                        }
                    })
                    # Keep overlap — last few sentences for context continuity
                    overlap_text = current_chunk[-self.overlap:]
                    current_chunk = overlap_text + "\n\n" + para
                else:
                    current_chunk = para
            else:
                current_chunk += "\n\n" + para
        
        if current_chunk.strip():
            chunks.append({
                "content": f"## {heading}\n\n{current_chunk.strip()}",
                "metadata": {
                    **metadata,
                    "section_heading": heading,
                    "chunk_index": start_idx + len(chunks),
                }
            })
        
        return chunks
```

#### Why Overlap Between Chunks?

```
Without overlap:
  Chunk 1: "JWT tokens are generated using HS256 algorithm."
  Chunk 2: "The secret key must be 256 bits long."
  
  Query: "How are JWT tokens generated?"
  → Finds Chunk 1, but misses the secret key detail!

With overlap (last 150 chars of Chunk 1 repeat in Chunk 2):
  Chunk 1: "JWT tokens are generated using HS256 algorithm."
  Chunk 2: "...using HS256 algorithm. The secret key must be 256 bits long."
  
  Query: "How are JWT tokens generated?"
  → Finds BOTH chunks → Complete answer!
```

#### Chunk Size — Why 500–1000 Characters?

| Size | Pros | Cons |
|---|---|---|
| Too small (100 chars) | Precise search | Loses context, too many chunks |
| Too large (5000 chars) | Full context | Vague search, exceeds model limits |
| **Sweet spot (500–1000)** | **Good balance** | **Best for most use cases** |

---

### Step 1.5 — Generate Embeddings (Text → Vectors)

Embeddings convert text into numerical vectors that capture **semantic meaning**. Similar meanings = similar vectors.

```python
# embeddings_generator.py
import boto3
import json
import numpy as np
from typing import List

class EmbeddingsGenerator:
    def __init__(self):
        self.bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
        self.model_id = "amazon.titan-embed-text-v2:0"
    
    def generate_embedding(self, text: str) -> List[float]:
        """Convert text to a 1024-dimensional vector"""
        
        response = self.bedrock.invoke_model(
            modelId=self.model_id,
            body=json.dumps({
                "inputText": text,
                "dimensions": 1024,       # vector dimensions
                "normalize": True          # unit vector for cosine similarity
            })
        )
        
        result = json.loads(response["body"].read())
        return result["embedding"]  # List of 1024 floats
    
    def embed_chunks(self, chunks: List[dict]) -> List[dict]:
        """Embed all chunks and attach vectors"""
        
        for i, chunk in enumerate(chunks):
            chunk["embedding"] = self.generate_embedding(chunk["content"])
            print(f"Embedded chunk {i+1}/{len(chunks)}")
        
        return chunks
```

#### Why Titan Embeddings v2 and Not Others?

| Model | Dimensions | Why / Why Not |
|---|---|---|
| **Titan Embed v2** | 256/512/1024 | Native Bedrock, flexible dims, multilingual |
| OpenAI text-embedding-3 | 256–3072 | Great quality BUT external API, data leaves AWS |
| Cohere Embed | 1024 | Available on Bedrock, good for English |
| Sentence Transformers | 384–768 | Open source BUT you manage infra |

**For Bedrock projects → Titan Embed v2 because:**
- No data leaves your AWS account (security/compliance)
- No extra API keys or billing
- Native integration with Bedrock Knowledge Bases
- Adjustable dimensions (cost vs quality tradeoff)

#### What Does an Embedding Look Like?

```
Input:  "The framework uses JWT for authentication"
Output: [0.0234, -0.0891, 0.1456, 0.0023, ..., -0.0567]  # 1024 numbers

Input:  "Auth tokens are generated with JSON Web Tokens"
Output: [0.0229, -0.0887, 0.1461, 0.0019, ..., -0.0571]  # Very similar!

Input:  "The weather is nice today"
Output: [0.4521, 0.2134, -0.3892, 0.7812, ..., 0.1234]   # Totally different!
```

**Cosine similarity:**
- JWT sentences: `0.96` (very similar meaning)
- JWT vs Weather: `0.12` (completely unrelated)

---

## PHASE 2: VECTOR STORAGE

### Step 2.1 — Store in Vector Database

```python
# vector_store.py
# Option A: Amazon OpenSearch Serverless (Production — Recommended)
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth

class OpenSearchVectorStore:
    def __init__(self, host, region="us-east-1"):
        credentials = boto3.Session().get_credentials()
        auth = AWS4Auth(
            credentials.access_key, credentials.secret_key,
            region, "aoss", session_token=credentials.token
        )
        
        self.client = OpenSearch(
            hosts=[{"host": host, "port": 443}],
            http_auth=auth,
            use_ssl=True,
            connection_class=RequestsHttpConnection,
        )
    
    def create_index(self, index_name="framework-docs"):
        """Create vector index with kNN settings"""
        
        body = {
            "settings": {
                "index": {"knn": True}
            },
            "mappings": {
                "properties": {
                    "content": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": 1024,
                        "method": {
                            "name": "hnsw",
                            "engine": "faiss",
                            "parameters": {"m": 16, "ef_construction": 512}
                        }
                    },
                    "metadata": {
                        "properties": {
                            "source_file": {"type": "keyword"},
                            "doc_type": {"type": "keyword"},
                            "framework_version": {"type": "keyword"},
                            "section_heading": {"type": "text"},
                        }
                    }
                }
            }
        }
        self.client.indices.create(index=index_name, body=body)
    
    def index_chunks(self, chunks, index_name="framework-docs"):
        """Store all chunks with embeddings"""
        for i, chunk in enumerate(chunks):
            self.client.index(
                index=index_name,
                body={
                    "content": chunk["content"],
                    "embedding": chunk["embedding"],
                    "metadata": chunk["metadata"],
                },
                id=f"chunk_{i}"
            )
    
    def search(self, query_embedding, k=5, filters=None):
        """Find top-k most similar chunks"""
        
        query = {
            "size": k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_embedding,
                        "k": k
                    }
                }
            }
        }
        
        # Add metadata filter if specified
        if filters:
            query["query"] = {
                "bool": {
                    "must": [query["query"]],
                    "filter": [{"term": {f"metadata.{k}": v}} for k, v in filters.items()]
                }
            }
        
        results = self.client.search(index="framework-docs", body=query)
        return results["hits"]["hits"]
```

#### Why OpenSearch and Not Others?

| Vector DB | Pros | Cons | When to Use |
|---|---|---|---|
| **OpenSearch Serverless** | AWS-native, scales auto, metadata filtering | Cost at scale | **Production on AWS (recommended)** |
| FAISS (local) | Free, fast, simple | No persistence, single machine | Prototyping, small datasets |
| Pinecone | Fully managed, easy API | External service, cost, data leaves AWS | Multi-cloud setups |
| pgvector (Postgres) | Use existing DB, SQL filtering | Slower for large vector search | Already using RDS/Aurora |
| ChromaDB | Simple, open source | Not production-grade | Local development/testing |

> **For Bedrock projects → OpenSearch Serverless** because it's the native integration for Bedrock Knowledge Bases.

---

## PHASE 3: RAG — RETRIEVAL AUGMENTED GENERATION

### Step 3.1 — The RAG Pipeline

```python
# rag_pipeline.py
import boto3
import json

class RAGPipeline:
    def __init__(self, vector_store, embeddings_generator):
        self.vector_store = vector_store
        self.embedder = embeddings_generator
        self.bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
    
    def answer_question(self, user_query: str, filters=None) -> str:
        """Full RAG pipeline: Query → Retrieve → Generate"""
        
        # STEP 1: Embed the user's query
        query_embedding = self.embedder.generate_embedding(user_query)
        
        # STEP 2: Retrieve relevant chunks from vector store
        results = self.vector_store.search(
            query_embedding=query_embedding,
            k=5,  # top 5 most relevant chunks
            filters=filters
        )
        
        # STEP 3: Build context from retrieved chunks
        context = self._build_context(results)
        
        # STEP 4: Build the prompt
        prompt = self._build_prompt(user_query, context)
        
        # STEP 5: Call Bedrock LLM (Claude)
        response = self._call_llm(prompt)
        
        return response
    
    def _build_context(self, search_results) -> str:
        """Format search results into readable context"""
        
        context_parts = []
        for i, hit in enumerate(search_results):
            source = hit["_source"]
            score = hit["_score"]
            metadata = source.get("metadata", {})
            
            context_parts.append(
                f"--- Source {i+1} (relevance: {score:.2f}) ---\n"
                f"File: {metadata.get('source_file', 'unknown')}\n"
                f"Section: {metadata.get('section_heading', 'N/A')}\n"
                f"Type: {metadata.get('doc_type', 'general')}\n\n"
                f"{source['content']}\n"
            )
        
        return "\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build a structured prompt with retrieved context"""
        
        return f"""You are an expert assistant for the Edle Framework. 
Your job is to help new engineers understand the framework quickly and accurately.

RULES:
- ONLY answer based on the provided context below
- If the context doesn't contain the answer, say "I don't have information about that in the documentation"
- Always cite which source document your answer comes from
- Include code examples when relevant
- Explain concepts simply, assuming the reader is new to the framework

RETRIEVED CONTEXT:
{context}

USER QUESTION: {query}

Provide a clear, detailed answer with examples where possible."""
    
    def _call_llm(self, prompt: str) -> str:
        """Call Claude on Bedrock"""
        
        response = self.bedrock.invoke_model(
            modelId="anthropic.claude-3-5-sonnet-20241022-v2:0",
            body=json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 4096,
                "temperature": 0.1,  # Low temp for factual accuracy
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            })
        )
        
        result = json.loads(response["body"].read())
        return result["content"][0]["text"]
```

#### Why RAG and Not Fine-Tuning?

> This is a very common interview question.

| Approach | RAG | Fine-Tuning |
|---|---|---|
| What it does | Retrieve fresh context + generate | Retrain model weights on your data |
| Data freshness | Always current (update vector DB) | Stale (must retrain on every change) |
| Cost | Cheap (no training, pay per query) | Expensive ($100s–$1000s per training run) |
| Hallucination | Low (grounded in real docs) | Higher (model may confuse training data) |
| Setup time | Hours | Days to weeks |
| When docs change | Re-embed changed docs only | Retrain entire model |
| Best for | Knowledge Q&A, docs, support | Style/tone, specific output formats |

> **For your use case (framework docs) → RAG is the clear winner.**

---

## PHASE 4: BUILDING THE BEDROCK AGENT

### Step 4.1 — Why an Agent and Not Just RAG?

```
Plain RAG:
  User: "How does auth work?"
  → Searches docs → Returns answer ✅
  
  User: "Show me the git history for the auth module"
  → ❌ Can't do this. RAG only searches static docs.

  User: "Create a starter project using the framework"
  → ❌ Can't do this. RAG can't execute actions.

Agent (RAG + Actions):
  User: "How does auth work?"
  → Agent decides: "I need docs" → Uses Knowledge Base → Returns answer ✅
  
  User: "Show me recent changes to auth module"  
  → Agent decides: "I need git history" → Calls Lambda → Returns git log ✅
  
  User: "Create a starter project"
  → Agent decides: "I need to scaffold" → Calls Lambda → Creates project ✅
```

---

### Step 4.2 — Agent Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     BEDROCK AGENT                            │
│                                                              │
│  ┌────────────────────────────────────┐                      │
│  │     ORCHESTRATION (Claude 3.5)     │                      │
│  │  "What does the user need?"        │                      │
│  │  "Which tool should I use?"        │                      │
│  │  "Is the answer complete?"         │                      │
│  └──────┬──────────┬──────────┬───────┘                      │
│         │          │          │                               │
│    ┌────▼───┐ ┌────▼───┐ ┌───▼────┐                         │
│    │  KB 1  │ │  KB 2  │ │  KB 3  │   Knowledge Bases        │
│    │  Docs  │ │  Code  │ │Version │   (Your RAG data)        │
│    └────────┘ └────────┘ └────────┘                          │
│         │          │          │                               │
│    ┌────▼──────────▼──────────▼────┐                         │
│    │        ACTION GROUPS          │  Lambda Functions        │
│    │  ┌───────────────────────┐    │                         │
│    │  │ search_code_examples  │    │                         │
│    │  │ get_version_diff      │    │                         │
│    │  │ scaffold_project      │    │                         │
│    │  │ run_framework_test    │    │                         │
│    │  └───────────────────────┘    │                         │
│    └───────────────────────────────┘                         │
│                                                              │
│    ┌───────────────────────────────┐                         │
│    │       GUARDRAILS              │                         │
│    │  - No hallucination allowed   │                         │
│    │  - Only framework topics      │                         │
│    │  - Block harmful content      │                         │
│    └───────────────────────────────┘                         │
└──────────────────────────────────────────────────────────────┘
```

---

### Step 4.3 — Create Knowledge Base (Managed RAG)

Instead of building RAG from scratch, **Bedrock Knowledge Bases automate everything.**

```python
# create_knowledge_base.py
import boto3

bedrock_agent = boto3.client("bedrock-agent", region_name="us-east-1")

# Step 1: Create Knowledge Base
kb_response = bedrock_agent.create_knowledge_base(
    name="edle-framework-docs",
    description="Documentation and code for the Edle Framework",
    roleArn="arn:aws:iam::123456789:role/BedrockKBRole",
    knowledgeBaseConfiguration={
        "type": "VECTOR",
        "vectorKnowledgeBaseConfiguration": {
            "embeddingModelArn": (
                "arn:aws:bedrock:us-east-1::foundation-model/"
                "amazon.titan-embed-text-v2:0"
            )
        }
    },
    storageConfiguration={
        "type": "OPENSEARCH_SERVERLESS",
        "opensearchServerlessConfiguration": {
            "collectionArn": "arn:aws:aoss:us-east-1:123456789:collection/xyz",
            "vectorIndexName": "framework-docs-index",
            "fieldMapping": {
                "vectorField": "embedding",
                "textField": "content",
                "metadataField": "metadata"
            }
        }
    }
)

kb_id = kb_response["knowledgeBase"]["knowledgeBaseId"]

# Step 2: Add Data Source (S3 bucket with your docs)
ds_response = bedrock_agent.create_data_source(
    knowledgeBaseId=kb_id,
    name="framework-documentation",
    dataSourceConfiguration={
        "type": "S3",
        "s3Configuration": {
            "bucketArn": "arn:aws:s3:::edle-framework-docs",
            "inclusionPrefixes": ["docs/", "code/", "changelog/"]
        }
    },
    vectorIngestionConfiguration={
        "chunkingConfiguration": {
            "chunkingStrategy": "SEMANTIC",
            "semanticChunkingConfiguration": {
                "maxTokens": 512,
                "bufferSize": 0,
                "breakpointPercentileThreshold": 95
            }
        }
    }
)

# Step 3: Start ingestion (converts + chunks + embeds + stores)
bedrock_agent.start_ingestion_job(
    knowledgeBaseId=kb_id,
    dataSourceId=ds_response["dataSource"]["dataSourceId"]
)
```

#### Why Bedrock Knowledge Base vs Manual RAG?

| Manual RAG | Bedrock Knowledge Base |
|---|---|
| Build converter, chunker, embedder yourself | All automated |
| Manage vector DB yourself | Managed OpenSearch |
| Write search logic | Built-in retrieval |
| Handle updates manually | Sync from S3 on trigger |
| More control, more work | Less control, less work |
| Best for: custom pipelines | Best for: fast production setup |

---

### Step 4.4 — Create Action Groups (Lambda Functions)

```python
# lambda_actions.py — Lambda function for agent action groups
import json
import subprocess
import os

def lambda_handler(event, context):
    """Handle Bedrock Agent action group invocations"""
    
    action = event.get("actionGroup")
    api_path = event.get("apiPath")
    parameters = event.get("parameters", [])
    
    # Convert parameters list to dict
    params = {p["name"]: p["value"] for p in parameters}
    
    if api_path == "/search-code":
        result = search_code_examples(params.get("query"))
    
    elif api_path == "/version-diff":
        result = get_version_diff(
            params.get("from_version"),
            params.get("to_version")
        )
    
    elif api_path == "/scaffold-project":
        result = scaffold_project(params.get("project_name"))
    
    else:
        result = {"error": f"Unknown action: {api_path}"}
    
    return {
        "messageVersion": "1.0",
        "response": {
            "actionGroup": action,
            "apiPath": api_path,
            "httpMethod": "GET",
            "httpStatusCode": 200,
            "responseBody": {
                "application/json": {
                    "body": json.dumps(result)
                }
            }
        }
    }

def search_code_examples(query):
    """Search framework source code for examples"""
    # In real implementation: search CodeCommit/GitHub
    return {"examples": ["auth_example.py", "pipeline_example.py"]}

def get_version_diff(from_v, to_v):
    """Get what changed between framework versions"""
    return {"changes": f"Differences between {from_v} and {to_v}: ..."}

def scaffold_project(name):
    """Generate a starter project structure"""
    return {"message": f"Created project '{name}' with standard template"}
```

---

### Step 4.5 — Create the Bedrock Agent

```python
# create_agent.py
import boto3
import json

bedrock_agent = boto3.client("bedrock-agent", region_name="us-east-1")

# Create the Agent
agent = bedrock_agent.create_agent(
    agentName="edle-framework-assistant",
    description="Helps new engineers understand the Edle Framework",
    foundationModel="anthropic.claude-3-5-sonnet-20241022-v2:0",
    instruction="""You are an expert assistant for the Edle Framework.
Your purpose is to help new engineers understand the framework quickly.

BEHAVIOR:
1. Always search the knowledge base first before answering
2. If docs don't have the answer, say so — NEVER make up information
3. Provide code examples whenever possible
4. Explain concepts step-by-step for beginners
5. When asked about version differences, use the version-diff action
6. Cite which documentation file your answer comes from

TONE: Friendly, patient, technical but accessible.
""",
    agentResourceRoleArn="arn:aws:iam::123456789:role/BedrockAgentRole",
    idleSessionTTLInSeconds=1800,
)

agent_id = agent["agent"]["agentId"]

# Associate Knowledge Base
bedrock_agent.associate_agent_knowledge_base(
    agentId=agent_id,
    agentVersion="DRAFT",
    knowledgeBaseId="KB_ID_HERE",
    description="Framework documentation, code, and version history",
    knowledgeBaseState="ENABLED"
)

# Create Action Group (Lambda-backed)
bedrock_agent.create_agent_action_group(
    agentId=agent_id,
    agentVersion="DRAFT",
    actionGroupName="framework-tools",
    actionGroupExecutor={"lambda": "arn:aws:lambda:us-east-1:123456789:function:edle-actions"},
    apiSchema={
        "payload": json.dumps({
            "openapi": "3.0.0",
            "info": {"title": "Framework Tools", "version": "1.0"},
            "paths": {
                "/search-code": {
                    "get": {
                        "summary": "Search for code examples in the framework",
                        "parameters": [{
                            "name": "query",
                            "in": "query",
                            "required": True,
                            "schema": {"type": "string"}
                        }]
                    }
                },
                "/version-diff": {
                    "get": {
                        "summary": "Get differences between framework versions",
                        "parameters": [
                            {"name": "from_version", "in": "query", "required": True, "schema": {"type": "string"}},
                            {"name": "to_version", "in": "query", "required": True, "schema": {"type": "string"}}
                        ]
                    }
                }
            }
        })
    }
)

# Prepare (compile) the agent
bedrock_agent.prepare_agent(agentId=agent_id)
```

---

### Step 4.6 — Add Guardrails

```python
# create_guardrails.py
bedrock = boto3.client("bedrock", region_name="us-east-1")

guardrail = bedrock.create_guardrail(
    name="framework-assistant-guardrail",
    description="Prevents hallucination and off-topic responses",
    
    topicPolicyConfig={
        "topicsConfig": [
            {
                "name": "off-topic",
                "definition": "Questions not related to the Edle Framework",
                "examples": [
                    "What's the weather?",
                    "Write me a poem",
                    "Help with my taxes"
                ],
                "type": "DENY"
            }
        ]
    },
    
    contentPolicyConfig={
        "filtersConfig": [
            {"type": "SEXUAL", "inputStrength": "HIGH", "outputStrength": "HIGH"},
            {"type": "HATE", "inputStrength": "HIGH", "outputStrength": "HIGH"},
            {"type": "VIOLENCE", "inputStrength": "HIGH", "outputStrength": "HIGH"},
        ]
    },
    
    contextualGroundingPolicyConfig={
        "filtersConfig": [
            {
                "type": "GROUNDING",
                "threshold": 0.7  # Must be 70% grounded in retrieved context
            },
            {
                "type": "RELEVANCE",
                "threshold": 0.7  # Answer must be 70% relevant to query
            }
        ]
    },
    
    blockedInputMessaging="Sorry, I can only help with Edle Framework questions.",
    blockedOutputMessaging="I couldn't generate a reliable answer. Please rephrase."
)
```

---

## AWS LAMBDA — The Engine That Runs Everything

> This section explains WHERE and HOW all the code above actually runs on AWS.

### What is Lambda?

```
ANALOGY: Lambda is like Uber for compute.

  EC2 = Buying a car
    You own a server 24/7. You pay whether you use it or not.
    You maintain it, update it, park it (scale it).

  Lambda = Calling an Uber
    AWS gives you a server ONLY when you need it.
    It runs your code, then disappears. You pay only for the ride.
    No maintenance, no parking, no idle cost.

TECHNICALLY:
  Lambda = AWS service (the platform)
  Lambda Function = YOUR code that runs on Lambda (the code you write)
  
  You write a Python function → Upload to Lambda → AWS runs it when triggered
```

### Lambda vs EC2 — When to Use Which?

```
┌────────────────────┬─────────────────────────┬─────────────────────────┐
│                    │ Lambda                  │ EC2                     │
├────────────────────┼─────────────────────────┼─────────────────────────┤
│ Runtime limit      │ 15 minutes max          │ Unlimited               │
│ Cost when idle     │ $0 (no charge)          │ ~$50-200/month          │
│ Scaling            │ Auto (0 to 1000s)       │ Manual / Auto-scaling   │
│ Maintenance        │ None (AWS manages)      │ You patch, update, etc. │
│ Best for           │ Short tasks, events     │ Long-running servers    │
│ Cold start         │ 1-3 sec on first call   │ None (always running)   │
│ Max memory         │ 10 GB                   │ Up to 768 GB            │
└────────────────────┴─────────────────────────┴─────────────────────────┘

FOR OUR GENAI PIPELINE:
  Lambda for:
    ✅ Processing one document upload (< 15 min)
    ✅ Answering one user question (< 30 sec)
    ✅ Running agent action groups (< 30 sec)
  
  EC2 for:
    ✅ Bulk re-indexing 10,000 documents (hours)
    ✅ Training/fine-tuning a model (days)
    ✅ Running a persistent API server
```

---

### How Lambda Functions Work — The Handler Pattern

Every Lambda function has a **handler** — a single function that AWS calls when the Lambda is triggered.

```python
# The most basic Lambda function
def lambda_handler(event, context):
    """
    event   = the INPUT data (what triggered this Lambda)
              - S3 upload? event has bucket name + file path
              - API call?  event has HTTP method + body + headers
              - Timer?     event has the scheduled time
    
    context = metadata about this invocation
              - function name, memory limit, time remaining
    
    return  = the OUTPUT (sent back to the caller)
    """
    
    # Your code here
    result = do_something(event)
    
    return {
        "statusCode": 200,
        "body": result
    }
```

---

### Our Pipeline Has 3 Lambda Functions

```
┌─────────────────────────────────────────────────────────────────┐
│                   OUR 3 LAMBDA FUNCTIONS                        │
│                                                                 │
│  LAMBDA 1: Ingestion Handler                                    │
│  ┌─────────────┐      ┌────────────────────────┐               │
│  │  S3 Upload  │─────▶│ lambda_ingestion_handler│               │
│  │  (trigger)  │      │                        │               │
│  └─────────────┘      │  1. Download file from S3              │
│                        │  2. Convert to text                    │
│                        │  3. Extract metadata                   │
│                        │  4. Chunk the text                     │
│                        │  5. Generate embeddings                │
│                        │  6. Store in OpenSearch                │
│                        └────────────────────────┘               │
│                                                                 │
│  LAMBDA 2: RAG Handler                                          │
│  ┌─────────────┐      ┌────────────────────────┐               │
│  │ API Gateway  │─────▶│ lambda_rag_handler     │               │
│  │ (user asks   │      │                        │               │
│  │  question)   │      │  1. Embed the question                │
│  └─────────────┘      │  2. Search OpenSearch                  │
│                        │  3. Build prompt with context          │
│                        │  4. Call Claude on Bedrock             │
│                        │  5. Return answer                      │
│                        └────────────────────────┘               │
│                                                                 │
│  LAMBDA 3: Agent Actions                                        │
│  ┌─────────────┐      ┌────────────────────────┐               │
│  │ Bedrock Agent│─────▶│ lambda_agent_actions   │               │
│  │ (agent needs │      │                        │               │
│  │  to do sth)  │      │  Route by apiPath:                    │
│  └─────────────┘      │  /search-code → search code            │
│                        │  /version-diff → compare versions      │
│                        │  /scaffold-project → create project    │
│                        └────────────────────────┘               │
└─────────────────────────────────────────────────────────────────┘
```

---

### Lambda Triggers — What Starts Each Lambda?

```
TRIGGER = an EVENT that tells AWS "run this Lambda function NOW"

TRIGGER 1: S3 Upload (for Ingestion Lambda)
──────────────────────────────────────────
  Someone uploads "auth_guide.pdf" to S3 bucket
  → S3 fires an event: "new file uploaded!"
  → AWS runs lambda_ingestion_handler
  → event = {"bucket": "docs", "key": "auth_guide.pdf"}
  → Lambda downloads file, processes it, stores embeddings

TRIGGER 2: API Gateway (for RAG Lambda)
──────────────────────────────────────────
  User sends HTTP request: POST /ask {"question": "How does auth work?"}
  → API Gateway receives the HTTP request
  → AWS runs lambda_rag_handler
  → event = {"body": {"question": "How does auth work?"}}
  → Lambda returns the answer as HTTP response

TRIGGER 3: Bedrock Agent (for Actions Lambda)
──────────────────────────────────────────
  Agent decides it needs to run a tool
  → Bedrock invokes lambda_agent_actions
  → event = {"apiPath": "/search-code", "parameters": [{"name":"query","value":"auth"}]}
  → Lambda executes the action, returns result to agent

TRIGGER 4: CloudWatch Timer (for Scheduled Re-indexing)
──────────────────────────────────────────
  "Run every night at 2 AM"
  → CloudWatch fires at 2:00 AM
  → AWS runs lambda_reindex_handler
  → Lambda checks for updated docs and re-embeds them
```

---

### Lambda Handler Code — Ingestion Example

```python
# lambda_ingestion_handler.py
import boto3
import os
from pipeline.orchestrator import PipelineOrchestrator

s3 = boto3.client("s3")
orchestrator = PipelineOrchestrator()

def lambda_handler(event, context):
    """
    TRIGGERED BY: S3 file upload
    DOES: Downloads file → Converts → Chunks → Embeds → Stores
    """
    
    # Extract file info from the S3 trigger event
    bucket = event["Records"][0]["s3"]["bucket"]["name"]
    key = event["Records"][0]["s3"]["object"]["key"]
    
    # Download the file to Lambda's temp storage
    local_path = f"/tmp/{os.path.basename(key)}"
    s3.download_file(bucket, key, local_path)
    
    # Run the full pipeline (convert → chunk → embed → store)
    chunks = orchestrator.process_single_file(local_path)
    
    return {
        "statusCode": 200,
        "body": f"Processed {key}: {len(chunks)} chunks indexed"
    }
```

### Lambda Handler Code — RAG Question Example

```python
# lambda_rag_handler.py
import json
from pipeline.rag_pipeline import RAGPipeline

rag = RAGPipeline()

def lambda_handler(event, context):
    """
    TRIGGERED BY: API Gateway (user sends a question)
    DOES: Embeds question → Searches vectors → Calls Claude → Returns answer
    """
    
    body = json.loads(event.get("body", "{}"))
    question = body.get("question", "")
    version_filter = body.get("version", None)
    
    filters = {}
    if version_filter:
        filters["framework_version"] = version_filter
    
    answer = rag.answer_question(question, filters=filters)
    
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps({"answer": answer})
    }
```

---

### Cold Start — The One Downside of Lambda

```
WHAT IS COLD START?
  First time a Lambda runs (or after ~15 min idle):
    AWS must: create container → load your code → import libraries → run
    This takes 1-3 seconds extra.

  After that (warm):
    Container already exists → runs instantly (~100ms)

TIMELINE:
  Request 1 (cold):  [===SETUP 2s===][==RUN 0.5s==]  Total: 2.5s
  Request 2 (warm):  [==RUN 0.5s==]                   Total: 0.5s
  Request 3 (warm):  [==RUN 0.5s==]                   Total: 0.5s
  ... 15 min idle ...
  Request 4 (cold):  [===SETUP 2s===][==RUN 0.5s==]  Total: 2.5s

SOLUTIONS:
  1. Provisioned Concurrency:
     Keep N containers always warm. Costs more but zero cold start.
     bedrock_lambda.put_provisioned_concurrency(
         FunctionName="rag-handler",
         ProvisionedConcurrentExecutions=5  # always 5 warm containers
     )
  
  2. Smaller packages:
     Fewer libraries = faster cold start.
     Use Lambda Layers for shared dependencies.
  
  3. Accept it:
     For most GenAI use cases, 2s extra on first call is fine.
     The LLM call itself takes 3-10 seconds anyway.
```

---

### Multiple Lambdas — How They Work Together

```
KEY INSIGHT: Each Lambda is INDEPENDENT.
  - Has its own trigger
  - Runs in its own container
  - Can run simultaneously (concurrently)
  - They share data via the CENTRAL DATABASE (OpenSearch)

EXAMPLE: 3 things happen at the same time

  10:00:01  User uploads "auth_guide_v2.pdf" to S3
            → S3 trigger → Ingestion Lambda starts processing
            → Converting, chunking, embedding...

  10:00:02  Another user asks "How does auth work?"
            → API Gateway → RAG Lambda starts answering
            → Searches existing vectors, calls Claude, returns answer

  10:00:03  Agent needs to search code examples
            → Bedrock → Actions Lambda runs /search-code
            → Searches GitHub, returns results to agent

  ALL 3 run at the same time, independently.
  They don't wait for each other.
  They all read/write to the same OpenSearch database.
```

---

### Deployment — How Code Gets from Your Laptop to AWS

```
DEVELOPMENT (your laptop):
  You write and test code locally.
  Files: orchestrator.py, chunker.py, embeddings.py, etc.
  Test with: python orchestrator.py (runs locally)

DEPLOYMENT (to AWS):
  Step 1: Package your code
    zip -r lambda_package.zip pipeline/ requirements.txt lambda_handler.py

  Step 2: Upload to Lambda
    aws lambda create-function \
      --function-name ingestion-handler \
      --runtime python3.12 \
      --handler lambda_handler.lambda_handler \
      --zip-file fileb://lambda_package.zip \
      --role arn:aws:iam::123456789:role/LambdaRole

  Step 3: Add trigger
    aws s3api put-bucket-notification-configuration \
      --bucket edle-framework-docs \
      --notification-configuration '{
        "LambdaFunctionConfigurations": [{
          "LambdaFunctionArn": "arn:aws:lambda:...:ingestion-handler",
          "Events": ["s3:ObjectCreated:*"]
        }]
      }'

  Step 4: Now it's live!
    Upload a file to S3 → Lambda runs automatically

IN PRODUCTION:
  Use Infrastructure-as-Code (IaC):
    - AWS CDK (Python/TypeScript)
    - AWS SAM (Serverless Application Model)
    - Terraform
  These define your Lambdas, triggers, and permissions in code,
  so deployment is repeatable and version-controlled.
```

---

### The Orchestrator vs Handler — Execution Flow

```
QUESTION: "Which runs first, the orchestrator or the handler?"

ANSWER: The HANDLER runs first — it is the entry point.
        The handler CALLS the orchestrator.

FLOW:
  S3 Upload → AWS → lambda_handler(event, context)    ← ENTRY POINT
                         │
                         ├── Extract file info from event
                         ├── Download file from S3
                         │
                         └── orchestrator.process_single_file(path)  ← CALLED BY HANDLER
                                  │
                                  ├── converter.convert(path)
                                  ├── extract_metadata(path)
                                  ├── chunker.chunk(text, metadata)
                                  ├── embedder.embed_chunks(chunks)
                                  └── vector_store.index_chunks(chunks)

ANALOGY:
  Handler = the receptionist (receives the call, routes it)
  Orchestrator = the manager (coordinates all the workers)
  converter, chunker, embedder = the workers (do the actual work)
```

---

## PHASE 5: DEPLOYMENT & INTERACTION

### Step 5.1 — Invoke the Agent

```python
# invoke_agent.py
import boto3

bedrock_agent_runtime = boto3.client("bedrock-agent-runtime", region_name="us-east-1")

def chat_with_agent(user_message: str, session_id: str):
    """Send a message to the framework assistant agent"""
    
    response = bedrock_agent_runtime.invoke_agent(
        agentId="AGENT_ID",
        agentAliasId="ALIAS_ID",
        sessionId=session_id,
        inputText=user_message,
    )
    
    # Stream the response
    full_response = ""
    for event in response["completion"]:
        if "chunk" in event:
            chunk_text = event["chunk"]["bytes"].decode("utf-8")
            full_response += chunk_text
            print(chunk_text, end="", flush=True)
    
    return full_response

# Example conversation
session = "engineer-onboarding-001"
chat_with_agent("What is the Edle Framework and how do I get started?", session)
chat_with_agent("Show me how authentication works in the framework", session)
chat_with_agent("What changed between v1.0 and v2.0?", session)
chat_with_agent("Create a starter project called my-first-app", session)
```

---

## Complete Flow — What Happens When a New Engineer Asks a Question

```
New Engineer: "How does the data pipeline work in Edle v2?"
                              │
                              ▼
                     ┌─────────────────┐
                     │  Bedrock Agent   │
                     │  (Orchestrator)  │
                     └────────┬────────┘
                              │
              ┌───────────────┤ Agent thinks:
              │               │ "I need docs about data pipeline in v2"
              │               │
              ▼               │
   ┌─────────────────┐       │
   │ GUARDRAIL CHECK │       │
   │ Is it on-topic? │       │
   │ YES ✅           │       │
   └────────┬────────┘       │
            │                 │
            ▼                 │
   ┌─────────────────┐       │
   │ Knowledge Base  │       │
   │ Query: "data    │       │
   │ pipeline v2"    │       │
   └────────┬────────┘       │
            │                 │
            ├── Embed query   │
            ├── Search vectors│
            ├── Find 5 chunks │
            │                 │
            ▼                 │
   Retrieved Context:         │
   • pipeline_guide.md §3     │
   • data_flow.py class DataPipeline
   • changelog.md v2 changes  │
            │                 │
            ▼                 │
   ┌─────────────────┐       │
   │ Claude generates │       │
   │ answer using     │       │
   │ retrieved context│       │
   └────────┬────────┘       │
            │                 │
            ▼                 │
   ┌─────────────────┐       │
   │ GUARDRAIL CHECK │       │
   │ Is it grounded?  │       │
   │ 92% grounded ✅  │       │
   └────────┬────────┘       │
            │                 │
            ▼                 │
   "The data pipeline in Edle v2 works as follows...
    [detailed answer with code examples]
    
    Sources: pipeline_guide.md, data_flow.py"
```

---


