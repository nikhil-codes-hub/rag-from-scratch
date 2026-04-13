# CLAUDE.md — RAG From Scratch

This file defines the spec for building a production-grade RAG pipeline from scratch.
Claude should follow this spec precisely. No frameworks. No shortcuts.

---

## Project Goal

Build a complete RAG pipeline on arXiv ML papers (cs.AI, cs.LG, cs.CL) using raw Python and PyTorch.
Every component must be implemented from scratch — no LangChain, no LlamaIndex, no RAG abstractions.
The goal is deep understanding of every design decision, not rapid delivery.

---

## Tech Stack

- Python 3.11+
- PyTorch (embedding inference only — no training)
- FAISS (facebook/faiss-cpu)
- sentence-transformers (BGE embeddings + cross-encoder)
- pdfplumber (PDF parsing)
- RAGAS (evaluation only — not pipeline)
- Ollama, OpenAI, or Azure OpenAI (LLM — pluggable, not core)
- azure-identity (Azure AD token auth for Azure OpenAI)
- python-dotenv (environment variable management)

**Never use:** LangChain, LlamaIndex, Haystack, or any RAG framework.

---

## Build Order — Follow Strictly

### Phase 1: Document Loading (start here)

**File:** `loader/arxiv_loader.py`

- Download arXiv papers via arXiv API (use `arxiv` Python package)
- Categories: cs.AI, cs.LG, cs.CL
- Target: 100 papers minimum
- Extract: title, abstract, full text, authors, arxiv_id, published_date
- Parse PDF using pdfplumber — extract text page by page
- Handle: multi-column layouts, equations (skip gracefully), references section (strip)
- Output: list of Document objects with fields: `doc_id`, `title`, `text`, `metadata`

```python
@dataclass
class Document:
    doc_id: str          # arxiv_id
    title: str
    text: str            # full extracted text
    metadata: dict       # authors, date, category, url
```

- Write unit tests in `tests/test_loader.py`
- Test with 5 papers before scaling to 100

---

### Phase 2: Chunking (three strategies, compare all three)

**File:** `chunking/chunker.py`

Implement all three strategies as separate classes with a common interface:

```python
class BaseChunker:
    def chunk(self, document: Document) -> List[Chunk]

class FixedSizeChunker(BaseChunker):
    # 512 tokens, 50 token overlap
    # Use tiktoken for token counting

class SentenceAwareChunker(BaseChunker):
    # Split on sentence boundaries (use nltk sent_tokenize)
    # Max 400 tokens per chunk, overlap at sentence level

class SemanticChunker(BaseChunker):
    # Embed each sentence with BGE
    # Merge adjacent sentences with cosine similarity > threshold
    # Target: chunks of 3-6 sentences
```

```python
@dataclass
class Chunk:
    chunk_id: str        # f"{doc_id}_chunk_{idx}"
    doc_id: str
    text: str
    token_count: int
    metadata: dict       # inherits from Document + chunk_start, chunk_end
```

- Write a comparison script `chunking/compare_strategies.py`
- Output: chunk count, avg chunk size, size distribution for each strategy
- This comparison becomes the first experiment writeup in the README

---

### Phase 3: Embeddings

**File:** `embeddings/bge_embedder.py`

- Model: `BAAI/bge-base-en-v1.5`
- Batch processing — never embed one chunk at a time
- Batch size: 32 (tunable)
- Normalize embeddings (L2 norm) — required for cosine similarity
- Cache embeddings to disk (numpy .npy files) — don't recompute on every run
- Add BGE instruction prefix for queries: `"Represent this sentence for searching relevant passages: "`

```python
class BGEEmbedder:
    def embed_documents(self, chunks: List[Chunk]) -> np.ndarray  # shape: (N, 768)
    def embed_query(self, query: str) -> np.ndarray               # shape: (768,)
    def load_or_compute(self, chunks, cache_path) -> np.ndarray   # cache-aware
```

- Write benchmark: time to embed 1000 chunks, memory usage
- Test: cosine similarity between a query and its expected answer chunk should be > 0.7

---

### Phase 4: FAISS Index

**File:** `index/faiss_index.py`

Two index types — implement both:

```python
class FlatIndex:
    # IndexFlatL2 — exact search, use for < 10k chunks
    # Build, save, load, search

class IVFIndex:
    # IndexIVFFlat — approximate search, use for > 10k chunks
    # nlist = sqrt(N), nprobe = 10
    # Requires training step before adding vectors
```

```python
# Common interface
def build(self, embeddings: np.ndarray) -> None
def search(self, query_embedding: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]  # distances, indices
def save(self, path: str) -> None
def load(self, path: str) -> None
```

- Start with FlatIndex, switch to IVFIndex when corpus > 10k chunks
- Write benchmark: search latency for k=5, k=10, k=20

---

### Phase 5: Retriever

**File:** `retriever/retriever.py`

```python
class Retriever:
    def __init__(self, index, chunks, embedder):
        ...

    def retrieve(self, query: str, k: int = 10) -> List[RetrievedChunk]:
        # 1. Embed query with BGE instruction prefix
        # 2. Search FAISS index → top-k indices + distances
        # 3. Map indices back to Chunk objects
        # 4. Return ranked list with scores
```

```python
@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float         # FAISS distance (lower = more similar for L2)
    rank: int
```

- Test: retrieve top-10 for 10 manual queries, inspect results
- At this point you can already evaluate retrieval quality before reranking

---

### Phase 6: Cross-Encoder Reranker

**File:** `reranker/cross_encoder_reranker.py`

- Model: `BAAI/bge-reranker-base`
- Input: query + each retrieved chunk (as pairs)
- Output: relevance score per pair
- Rerank top-k from retriever, return top-5

```python
class CrossEncoderReranker:
    def rerank(self, query: str, chunks: List[RetrievedChunk], top_n: int = 5) -> List[RetrievedChunk]:
        # Score all (query, chunk) pairs
        # Sort by cross-encoder score descending
        # Return top_n
```

- Write comparison: retrieval-only Recall@5 vs reranked Recall@5
- Expected improvement: 5-15% recall gain from reranking

---

### Phase 7: Evaluation Framework

**File:** `eval/evaluator.py`

This is the most important phase. Build it before the LLM integration.

**Step 1: Create labeled dataset**

- Manually write 200 (query, relevant_chunk_id) pairs
- Queries should be natural language questions answerable from the corpus
- Mix of: factual ("What is the BERT architecture?"), conceptual ("How does attention mechanism work?"), comparative ("What is the difference between GPT and BERT?")
- Save as `eval/labeled_pairs.json`

```json
[
  {
    "query_id": "q001",
    "query": "What is the transformer attention mechanism?",
    "relevant_chunk_ids": ["arxiv_1706.03762_chunk_3", "arxiv_1706.03762_chunk_5"]
  }
]
```

**Step 2: Implement metrics**

```python
class Evaluator:
    def precision_at_k(self, retrieved_ids, relevant_ids, k) -> float
    def recall_at_k(self, retrieved_ids, relevant_ids, k) -> float
    def mrr(self, retrieved_ids, relevant_ids) -> float          # Mean Reciprocal Rank
    def evaluate_pipeline(self, pipeline, labeled_pairs, k=5) -> dict
```

**Step 3: Run evaluation at each stage**

- After retriever: evaluate retrieval-only
- After reranker: evaluate reranked results
- Document the improvement — this becomes your experiment result

**Target metrics:**
- Recall@5 > 90%
- Precision@5 > 85%
- MRR > 0.80

---

### Phase 8: LLM Integration

**File:** `generator/generator.py`

- Support three backends: Ollama (local), OpenAI (cloud), and Azure OpenAI (cloud with AD auth)
- Pluggable — swap backends via `config.yaml` without changing pipeline code
- Azure OpenAI supports two auth modes:
  - **Azure AD (Entra ID) token auth** — uses `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET` via `ClientSecretCredential`
  - **API key auth** — falls back to `AZURE_OPENAI_API_KEY` if tenant vars are absent
- Prompt template must include: query + top-5 retrieved chunks + instruction to cite sources

```python
class Generator:
    def generate(self, query: str, context_chunks: List[RetrievedChunk]) -> GeneratedAnswer

@dataclass
class GeneratedAnswer:
    answer: str
    source_chunks: List[RetrievedChunk]
    model_used: str
```

Prompt template:
```
You are a research assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't know."
Always cite the source paper.

Context:
{chunk_1_text} [Source: {title_1}]
{chunk_2_text} [Source: {title_2}]
...

Question: {query}
Answer:
```

---

### Phase 9: End-to-End Pipeline

**File:** `pipeline.py`

Wire everything together:

```python
class RAGPipeline:
    def __init__(self, config: dict):
        self.loader = ArxivLoader(config)
        self.chunker = get_chunker(config['chunking_strategy'])
        self.embedder = BGEEmbedder(config)
        self.index = get_index(config['index_type'])
        self.retriever = Retriever(self.index, self.embedder)
        self.reranker = CrossEncoderReranker(config)
        self.generator = Generator(config)

    def ingest(self, papers: List[str]) -> None:
        # Load → Chunk → Embed → Index

    def query(self, question: str) -> GeneratedAnswer:
        # Retrieve → Rerank → Generate
```

Config-driven — all parameters in `config.yaml`:
```yaml
chunking:
  strategy: sentence_aware
  chunk_size: 400
embeddings:
  model: sentence-transformers/all-MiniLM-L6-v2  # or BAAI/bge-base-en-v1.5
index:
  type: flat
retriever:
  k: 10
reranker:
  model: BAAI/bge-reranker-v2-m3
  top_n: 5
llm:
  backend: azure_openai  # ollama | openai | azure_openai
```

Environment variables (via `.env` file, loaded by `python-dotenv`):
```bash
# Azure OpenAI (AD token auth)
AZURE_TENANT_ID=<tenant-id>
AZURE_CLIENT_ID=<client-id>
AZURE_CLIENT_SECRET=<client-secret>
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-12-01-preview

# Offline mode (behind VPN/firewall)
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

CLI supports offline ingestion from local PDFs:
```bash
# Ingest from local PDFs (no network)
python -m pipeline --config config.yaml --ingest --local
# Query (auto-loads saved index)
python -m pipeline --config config.yaml --query "What is attention?"
```

---

### Phase 10: RAGAS Integration

**File:** `eval/ragas_eval.py`

- Run RAGAS evaluation on 50 end-to-end examples
- Metrics: faithfulness, answer relevancy, context precision, context recall
- Compare RAGAS scores across chunking strategies

---

## Code Standards

- Type hints on every function
- Docstrings on every class and public method
- No print statements — use Python logging
- Every module has a corresponding test file in `tests/`
- No hardcoded paths — use config or environment variables
- `requirements.txt` must be exact versions (pip freeze)

---

## File Structure

```
rag-from-scratch/
├── CLAUDE.md
├── README.md
├── config.yaml
├── requirements.txt
├── .env                   # credentials (gitignored)
├── .gitignore
├── pipeline.py
├── loader/
│   ├── __init__.py
│   └── arxiv_loader.py    # arXiv API + load_local() for offline PDFs
├── chunking/
│   ├── __init__.py
│   ├── chunker.py
│   └── compare_strategies.py
├── embeddings/
│   ├── __init__.py
│   └── bge_embedder.py    # configurable model, BGE prefix auto-detection
├── index/
│   ├── __init__.py
│   └── faiss_index.py
├── retriever/
│   ├── __init__.py
│   └── retriever.py
├── reranker/
│   ├── __init__.py
│   └── cross_encoder_reranker.py
├── generator/
│   ├── __init__.py
│   └── generator.py       # Ollama + OpenAI + Azure OpenAI (AD token auth)
├── eval/
│   ├── __init__.py
│   ├── evaluator.py
│   ├── ragas_eval.py
│   └── labeled_pairs.json # 200 labeled query-document pairs
├── docs/
│   └── labeled_pairs_reference.md
├── data/
│   ├── papers/            # local PDFs for offline ingestion
│   └── embeddings/        # cached .npy, .index, .chunks.pkl
└── tests/
    ├── test_loader.py
    ├── test_chunking.py
    ├── test_embeddings.py
    ├── test_retriever.py
    └── test_reranker.py
```

---

## What Success Looks Like

1. ✅ End-to-end pipeline runs on arXiv papers (online or offline from local PDFs)
2. ✅ Evaluation framework with 200 labeled pairs
3. Recall@5 > 90%, Precision@5 > 85% (tuning in progress)
4. Chunking strategy comparison with numbers (pending)
5. ✅ Clean README that a senior engineer can read in 5 minutes and understand every decision
6. ✅ No framework dependencies in the core pipeline
7. ✅ Azure OpenAI with AD token auth (service principal)
8. ✅ Offline mode: local PDFs + cached HuggingFace models (no network required)
9. ✅ Persistent index: query without re-ingestion

---

## Build Sequence Reminder

Phase 1 (Loader) → Phase 2 (Chunking) → Phase 3 (Embeddings) → Phase 4 (Index) → Phase 5 (Retriever) → **Eval first pass here** → Phase 6 (Reranker) → **Eval second pass** → Phase 7 (Full Evaluator) → Phase 8 (Generator) → Phase 9 (Pipeline) → Phase 10 (RAGAS)

Do not skip the eval passes. Retrieval quality must be verified before adding the LLM layer.
