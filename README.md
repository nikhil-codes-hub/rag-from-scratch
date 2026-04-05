# RAG From Scratch

A production-grade Retrieval-Augmented Generation pipeline built from first principles — no LangChain, no LlamaIndex, no RAG frameworks. Every component implemented in raw Python and PyTorch.

**Domain:** arXiv ML papers (cs.AI, cs.LG, cs.CL)

---

## Why From Scratch?

Most RAG tutorials hide the hard parts behind framework abstractions. This project exposes every decision:

- How chunking strategy affects retrieval quality
- Why BGE embeddings outperform OpenAI embeddings on technical text
- What a cross-encoder reranker actually does to your recall numbers
- How to build an eval framework without RAGAS (then with it)

Built to understand the internals — not to ship fast.

---

## Architecture

```
arXiv Papers (PDF)
      ↓
Document Loader + Parser
      ↓
Chunking (fixed-size, sentence-aware, semantic)
      ↓
BGE Embeddings (BAAI/bge-base-en-v1.5)
      ↓
FAISS Index (flat L2 → IVF for scale)
      ↓
Retriever (top-k semantic search)
      ↓
Cross-Encoder Reranker (BAAI/bge-reranker-base)
      ↓
LLM (local via Ollama or OpenAI)
      ↓
Answer + Source Attribution
      ↓
Evaluation (Precision@K, Recall@K, MRR, RAGAS)
```

---

## Components

| Module | Description | Status |
|---|---|---|
| `loader/` | PDF parsing, text extraction, metadata handling | 🔄 In progress |
| `chunking/` | Fixed-size, sentence-aware, semantic chunking strategies | 📋 Planned |
| `embeddings/` | BGE embedding wrapper, batch processing, caching | 📋 Planned |
| `index/` | FAISS flat index → IVF index for scale | 📋 Planned |
| `retriever/` | Top-k semantic search, MMR diversity | 📋 Planned |
| `reranker/` | Cross-encoder reranker, score normalization | 📋 Planned |
| `generator/` | LLM integration, prompt templates, source attribution | 📋 Planned |
| `eval/` | Manual labeled pairs, Precision@K, Recall@K, MRR, RAGAS | 📋 Planned |

---

## Evaluation Philosophy

Retrieval quality is measured before generation. A RAG system with poor retrieval cannot be fixed by a better LLM.

Target metrics on 200+ labeled query-document pairs:
- Recall@5 > 90%
- Precision@5 > 85%
- MRR > 0.80

Inspired by production experience: Gap-Analyser (BGE + FAISS + cross-encoder) achieved 96.4% recall and 91.5% precision on 1,544 labeled pairs in an enterprise setting.

---

## Chunking Strategy Comparison

One of the key experiments in this project — three strategies compared on the same dataset:

| Strategy | Description | Expected tradeoff |
|---|---|---|
| Fixed-size | 512 tokens, 50 token overlap | Fast, lossy on sentence boundaries |
| Sentence-aware | Split on sentence boundaries, max 400 tokens | Better coherence, slightly slower |
| Semantic | Embed sentences, merge similar adjacent sentences | Best quality, most expensive |

---

## Tech Stack

- **Python 3.11+**
- **PyTorch** — embedding inference
- **FAISS** — vector indexing and search
- **sentence-transformers** — BGE embeddings + cross-encoder reranker
- **pdfplumber** — PDF parsing
- **RAGAS** — retrieval evaluation framework
- **Ollama** (optional) — local LLM inference

No LangChain. No LlamaIndex. No abstractions that hide the mechanics.

---

## Setup

```bash
git clone https://github.com/nikhil-codes-hub/rag-from-scratch
cd rag-from-scratch
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Progress

- [ ] Document loader + arXiv PDF parsing
- [ ] Chunking module (3 strategies)
- [ ] BGE embedding wrapper + FAISS index
- [ ] Top-k retriever
- [ ] Cross-encoder reranker
- [ ] Manual eval dataset (200 labeled pairs)
- [ ] Evaluation framework (Precision@K, Recall@K, MRR)
- [ ] RAGAS integration
- [ ] LLM integration + end-to-end pipeline
- [ ] Chunking strategy comparison writeup

---

## Author

Nikhil Lepakshi Krishna — Senior ML/AI Engineer at Amadeus Labs, Bengaluru.
Production RAG system: Gap-Analyser (96.4% recall, 91.5% precision, 1,544 labeled pairs).
MS in Data Science, Deakin University (2026).
