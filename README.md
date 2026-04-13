# RAG From Scratch

A production-grade Retrieval-Augmented Generation pipeline built from first principles — no LangChain, no LlamaIndex, no RAG frameworks. Every component implemented in raw Python and PyTorch.

**Domain:** arXiv ML papers (cs.AI, cs.LG, cs.CL)

---

## Why From Scratch?

Most RAG tutorials hide the hard parts behind framework abstractions. This project exposes every decision:

- How chunking strategy affects retrieval quality
- Why embedding model selection matters for technical text
- What a cross-encoder reranker actually does to your recall numbers
- How to build an eval framework without RAGAS (then with it)

Built to understand the internals — not to ship fast.

---

## Pipeline Flow

The pipeline has two phases: **Ingestion** (offline, run once) and **Query** (online, per question).

### Ingestion Phase: PDF → Searchable Index

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE                          │
│                                                                    │
│  ┌──────────┐    ┌───────────┐    ┌───────────┐    ┌───────────┐  │
│  │  1. LOAD  │───▶│ 2. CHUNK  │───▶│ 3. EMBED  │───▶│ 4. INDEX  │  │
│  │  (PDFs)  │    │(Sentences)│    │ (Vectors) │    │  (FAISS)  │  │
│  └──────────┘    └───────────┘    └───────────┘    └───────────┘  │
│                                                                    │
│  84 papers       3,907 chunks     (3907, 384)       IndexFlatIP   │
│  pdfplumber      ~400 tokens ea   all-MiniLM-L6-v2  cosine sim    │
└─────────────────────────────────────────────────────────────────────┘
```

### Query Phase: Question → Grounded Answer

```
┌─────────────────────────────────────────────────────────────────────┐
│                          QUERY PIPELINE                            │
│                                                                    │
│  "What is the           ┌───────────┐                              │
│   attention             │ 5.RETRIEVE│   Embed query with same      │
│   mechanism?" ─────────▶│  (top-k)  │   model, search FAISS       │
│                         └─────┬─────┘   index for k=10 nearest     │
│                               │         vectors by cosine sim      │
│                               ▼                                    │
│                         ┌───────────┐                              │
│                         │ 6.RERANK  │   Cross-encoder scores       │
│                         │  (top-n)  │   (query, chunk) jointly     │
│                         └─────┬─────┘   → top 5 most relevant      │
│                               │                                    │
│                               ▼                                    │
│                         ┌───────────┐                              │
│                         │7.GENERATE │   Prompt with context        │
│                         │   (LLM)   │   → Azure OpenAI (GPT-4o)   │
│                         └─────┬─────┘   → grounded answer          │
│                               │                                    │
│                               ▼                                    │
│                     Answer + Source Citations                       │
└─────────────────────────────────────────────────────────────────────┘
```

### Step-by-Step Detail

#### Step 1 — Document Loading (`loader/arxiv_loader.py`)
PDF files from `data/papers/` are parsed using **pdfplumber**, which extracts text page-by-page. A regex heuristic strips the References section (everything after "References" / "Bibliography"). Whitespace artifacts from multi-column layouts are normalized (dehyphenation, space collapsing).

> **Example:** `1706.03762v5.pdf` → `Document(doc_id="1706.03762v5", text="Attention Is All You Need...", 45,230 chars)`

#### Step 2 — Chunking (`chunking/chunker.py`)
Documents are split into overlapping chunks of ~400 tokens using **SentenceAwareChunker** (default). NLTK's `sent_tokenize` first splits text into sentences, then a greedy algorithm packs consecutive sentences into chunks without exceeding the token budget. The last sentence of each chunk overlaps into the next chunk for context continuity.

Three strategies are implemented:
| Strategy | How It Works | Tradeoff |
|---|---|---|
| **`sentence_aware`** (default) | NLTK sentence split → greedy packing to 400 tokens | Best speed/quality balance — no model needed |
| `fixed_size` | Sliding window of 512 tokens with 50-token overlap | Fastest, but cuts mid-sentence |
| `semantic` | Embeds each sentence, merges adjacent by cosine similarity | Best coherence, but runs model at chunk time |

> **Example:** A 45K-char paper → ~28 chunks, each containing 3–8 complete sentences.
> Chunk ID format: `1706.03762v5_chunk_0`, `1706.03762v5_chunk_1`, ...

#### Step 3 — Embedding (`embeddings/bge_embedder.py`)
Each chunk's text is encoded into a **384-dimensional dense vector** using `sentence-transformers/all-MiniLM-L6-v2`. All vectors are **L2-normalized** so that dot product equals cosine similarity. Embeddings are cached to disk with a SHA256 content hash — if the corpus changes, the cache auto-invalidates.

> **Example:** `"The transformer uses self-attention..."` → `[0.048, -0.127, 0.014, ..., 0.053]` (384 floats, norm=1.0)

#### Step 4 — Indexing (`index/faiss_index.py`)
The embedding matrix `(3907, 384)` is loaded into a **FAISS `IndexFlatIP`** — an exact brute-force inner-product index. Because vectors are L2-normalized, inner product = cosine similarity. At ~4K vectors, exact search completes in <1ms, so no approximate index (IVF/HNSW) is needed. An IVF implementation is included for scaling beyond 10K chunks.

#### Step 5 — Retrieval (`retriever/retriever.py`)
The user's query is embedded with the **same model** as the documents. FAISS returns the **top-k** (default 10) chunk indices and cosine similarity scores. These indices are mapped back to `Chunk` objects.

> **Key detail:** The bi-encoder encodes query and documents **independently** — fast (searches all 3,907 chunks in <1ms) but limited to comparing compressed vector representations.

#### Step 6 — Reranking (`reranker/cross_encoder_reranker.py`)
A **cross-encoder** (`BAAI/bge-reranker-v2-m3`) rescores the top-k candidates. Unlike the bi-encoder, the cross-encoder processes `[query + chunk]` as a **single input** through a full transformer — every token in the query attends to every token in the chunk. This captures exact term matching, paraphrases, and negation that the bi-encoder misses. Top-n (default 5) results are returned.

> **Why two stages?** Running the cross-encoder on all 3,907 chunks would take ~30s. Instead: bi-encoder narrows to 10 candidates in <1ms, then cross-encoder rescores 10 pairs in ~200ms.
>
> **Real impact:** In testing, the cross-encoder promoted a chunk from retrieval rank #5 to reranked rank #1 — the bi-encoder missed its relevance, the cross-encoder caught it.

#### Step 7 — Generation (`generator/generator.py`)
The top-n reranked chunks are formatted into a structured prompt with source titles. The prompt instructs the LLM: *"Answer using ONLY the provided context. If the answer is not in the context, say I don't know."* This grounding prevents hallucination. The prompt is sent to **Azure OpenAI (GPT-4o)** via Azure AD token authentication.

> **Example prompt:**
> ```
> Context:
> [1] The Transformer architecture replaces recurrence with self-attention...
> [Source: Attention Is All You Need]
>
> [2] Multi-head attention allows the model to jointly attend to information...
> [Source: Attention Is All You Need]
>
> Question: What is the transformer attention mechanism?
> Answer:
> ```

### Evaluation

Retrieval quality is measured **before** generation — a RAG system with poor retrieval cannot be fixed by a better LLM.

| Metric | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| **Precision@k** | 0.440 | 0.337 | 0.236 | 0.140 |
| **Recall@k** | 0.219 | 0.503 | 0.588 | 0.694 |
| **MRR** | 0.440 | 0.519 | 0.534 | 0.547 |

Evaluated on 200 manually labeled query-document pairs across 85 papers (3,907 chunks). Bi-encoder retrieval only (no reranking).

---

## Components

| Module | Description | Key File |
|---|---|---|
| `loader/` | arXiv API + local PDF loading, pdfplumber text extraction | `arxiv_loader.py` |
| `chunking/` | 3 strategies: fixed-size, sentence-aware, semantic | `chunker.py` |
| `embeddings/` | SentenceTransformer wrapper, L2 norm, SHA256-cached | `bge_embedder.py` |
| `index/` | FAISS IndexFlatIP (exact) + IndexIVFFlat (approximate) | `faiss_index.py` |
| `retriever/` | Query embedding → FAISS top-k → RetrievedChunk mapping | `retriever.py` |
| `reranker/` | Cross-encoder (query, chunk) joint scoring | `cross_encoder_reranker.py` |
| `generator/` | Prompt template + Ollama / OpenAI / Azure OpenAI backends | `generator.py` |
| `eval/` | 200 labeled pairs, Precision@K, Recall@K, MRR, RAGAS | `evaluator.py`, `ragas_eval.py` |

---

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/nikhil-codes-hub/rag-from-scratch
cd rag-from-scratch
python -m venv rag_env
source rag_env/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

Copy and edit the `.env` file with your credentials:

```bash
# Required for Azure OpenAI (AD token auth):
AZURE_TENANT_ID=<your-tenant-id>
AZURE_CLIENT_ID=<your-client-id>
AZURE_CLIENT_SECRET=<your-client-secret>
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-12-01-preview

# Or for standard OpenAI:
# OPENAI_API_KEY=<your-key>

# For offline mode (behind VPN/firewall):
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

### 3. Add papers and ingest

**Option A — From arXiv (requires internet):**
```bash
python -m pipeline --config config.yaml --ingest
# Or specific papers:
python -m pipeline --config config.yaml --ingest --arxiv-ids 1706.03762 1810.04805
```

**Option B — From local PDFs (offline mode):**
```bash
# Place PDFs in data/papers/
curl -k -o data/papers/1706.03762v1.pdf https://arxiv.org/pdf/1706.03762v1
# Ingest from local files
python -m pipeline --config config.yaml --ingest --local
```

### 4. Query

```bash
# Query (auto-loads saved index — no re-ingestion needed)
python -m pipeline --config config.yaml --query "What is the transformer attention mechanism?"

# Or custom PDF directory:
python -m pipeline --config config.yaml --ingest --local --pdf-dir /path/to/pdfs
```

---

## LLM Backend Configuration

Set the backend in `config.yaml` under the `llm` section:

```yaml
llm:
  backend: azure_openai  # ollama | openai | azure_openai
```

| Backend | Auth Method | Required Env Vars |
|---|---|---|
| `ollama` | None (local) | Ollama running on `localhost:11434` |
| `openai` | API key | `OPENAI_API_KEY` |
| `azure_openai` | Azure AD (service principal) | `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_OPENAI_ENDPOINT` |
| `azure_openai` | API key (fallback) | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` |

Azure OpenAI automatically uses AD token auth when tenant/client credentials are present, falling back to API key auth otherwise.

---

## Running Evaluation

### Retrieval metrics

```bash
python -c "
from dotenv import load_dotenv; load_dotenv()
import yaml, json; from pipeline import RAGPipeline
config = yaml.safe_load(open('config.yaml'))
p = RAGPipeline(config)
p.load_index('data/embeddings/faiss.index')
for k in [1, 3, 5, 10]:
    r = p.evaluate_retrieval('eval/labeled_pairs.json', k=k)
    print(f'k={k}  P@k={r[f\"precision@{k}\"]:.3f}  R@k={r[f\"recall@{k}\"]:.3f}  MRR={r[\"mrr\"]:.3f}')
"
```

### RAGAS end-to-end evaluation

```bash
python -m eval.ragas_eval --config config.yaml --n 20
```

RAGAS metrics: faithfulness, answer relevancy, context precision, context recall.

---

## Tech Stack

- **Python 3.12+**
- **PyTorch** — embedding inference
- **FAISS** — vector indexing and search
- **sentence-transformers** — embeddings + cross-encoder reranker
- **pdfplumber** — PDF parsing
- **RAGAS** — retrieval evaluation framework
- **openai + azure-identity** — Azure OpenAI with AD token auth
- **python-dotenv** — environment variable management

No LangChain. No LlamaIndex. No abstractions that hide the mechanics.

---

## Progress

- [x] Document loader + arXiv PDF parsing + local PDF loading
- [x] Chunking module (3 strategies)
- [x] Embedding wrapper + FAISS index
- [x] Top-k retriever
- [x] Cross-encoder reranker
- [x] Manual eval dataset (200 labeled pairs)
- [x] Evaluation framework (Precision@K, Recall@K, MRR)
- [x] RAGAS integration
- [x] LLM integration (Ollama, OpenAI, Azure OpenAI)
- [x] End-to-end pipeline with CLI
- [x] Offline mode (local PDFs + cached HuggingFace models)
- [x] Persistent index (query without re-ingestion)
- [x] Chunking strategy comparison writeup

---

## Author

Nikhil Lepakshi Krishna — Senior ML/AI Engineer at Amadeus Labs, Bengaluru.
Production RAG system: Gap-Analyser (96.4% recall, 91.5% precision, 1,544 labeled pairs).
MS in Data Science, Deakin University (2026).
