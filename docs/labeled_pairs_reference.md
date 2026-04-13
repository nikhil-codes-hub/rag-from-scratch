# Labeled Pairs Dataset Reference

## Overview

**File:** `eval/labeled_pairs.json`
**Entries:** 200 labeled query-document pairs
**Purpose:** Ground truth dataset for evaluating the RAG pipeline's retrieval and generation quality.

---

## Schema

Each entry has the following fields:

| Field | Type | Required By | Description |
|---|---|---|---|
| `query_id` | `string` | Evaluator | Unique identifier, `q001`–`q200` |
| `query` | `string` | Evaluator, RAGAS | Natural language question answerable from arXiv ML papers |
| `relevant_chunk_ids` | `list[string]` | Evaluator | Chunk IDs matching format `{arxiv_id}_chunk_{idx}` |
| `ground_truth_answer` | `string` | RAGAS | Reference answer for RAGAS `context_recall` and `ground_truth` field |

### Chunk ID Format

Chunk IDs follow the pattern produced by `chunking/chunker.py`:
```
{doc_id}_chunk_{idx}
```
Example: `1706.03762v1_chunk_3` → arXiv paper 1706.03762v1, chunk index 3.

**Important:** The `relevant_chunk_ids` reference specific chunk indices that depend on the chunking strategy and parameters used during ingestion. If you change the chunking strategy or `chunk_size` in `config.yaml`, the actual chunk boundaries will shift and these IDs may no longer align. Re-labeling may be needed after significant chunking changes.

---

## How It's Used

### 1. Retrieval Evaluation (`eval/evaluator.py`)

The `Evaluator` class loads this file and computes:

- **Precision@K** — fraction of top-K retrieved chunks that are relevant
- **Recall@K** — fraction of all relevant chunks found in top-K
- **MRR** — mean reciprocal rank of the first relevant result

```python
from eval.evaluator import Evaluator
evaluator = Evaluator("eval/labeled_pairs.json")
results = evaluator.evaluate_pipeline(retrieve_fn, k=5)
```

### 2. RAGAS End-to-End Evaluation (`eval/ragas_eval.py`)

The RAGAS script reads `query` and `ground_truth_answer` fields to build a HuggingFace Dataset. It then runs the full pipeline (retrieve → rerank → generate) and evaluates:

- **Faithfulness** — are answer claims supported by retrieved context?
- **Answer Relevancy** — does the answer address the question?
- **Context Precision** — are relevant chunks ranked higher?
- **Context Recall** — do retrieved chunks cover the reference answer?

```bash
OPENAI_API_KEY=sk-... python -m eval.ragas_eval --config config.yaml --n 50
```

---

## Query Distribution

The 200 queries are organized into thematic categories covering the ML/AI/NLP landscape:

| Category | Query Range | Count | Topics |
|---|---|---|---|
| **Transformer Fundamentals** | q001–q020 | 20 | Attention, multi-head, positional encoding, encoder/decoder, FFN, residual connections |
| **Landmark Models** | q021–q050 | 30 | ViT, CLIP, T5, GPT-2/3, XLNet, RoBERTa, BART, ELECTRA, BERT variants |
| **Attention & GNNs** | q051–q055 | 5 | GAT, GANs, VAEs, diffusion models, stable diffusion |
| **Training & Optimization** | q056–q066 | 11 | Cross-entropy, Adam, gradient clipping, warmup, BPE, activation functions |
| **Retrieval & Indexing** | q067–q073 | 7 | FAISS, IVF, cosine similarity, cross-encoder, bi-encoder, SBERT, BGE |
| **Modern LLM Architectures** | q074–q100 | 27 | Llama 2, Mistral, GQA, Mamba, SSM, speculative decoding, quantization, LoRA |
| **Scaling & Training** | q101–q110 | 10 | PaLM, pre/post-norm, MoE, Chinchilla, GPT-4, scaling laws, ALiBi |
| **RAG & Retrieval** | q111–q120 | 10 | RAG advantages, HNSW, PQ, MRR, Precision@K, Recall@K, RAGAS metrics |
| **Training Techniques** | q121–q150 | 30 | Teacher forcing, sparse attention, self-instruct, RLHF, PPO, DPO, ColBERT, BM25 |
| **Advanced Concepts** | q151–q200 | 50 | Semantic search, complexity, context windows, hybrid retrieval, model merging, source attribution |

### Question Types

Per the CLAUDE.md specification, the dataset mixes three question types:

- **Factual** (~40%): "What is the GPT-3 architecture and how large is it?"
- **Conceptual** (~35%): "How does the attention mechanism relate to information retrieval?"
- **Comparative** (~25%): "What is the difference between LoRA and full fine-tuning?"

---

## arXiv Papers Referenced

The dataset references chunks from **~70 distinct arXiv papers**. Key papers with the most query coverage:

| arXiv ID | Paper | Queries Referencing |
|---|---|---|
| `1706.03762v1` | Attention Is All You Need | q001, q004, q005, q009–q013, q017, q020, q028, q056–q059, q061, q064, q096, q100, q102, q105–q107, q121, q126, q152, q155, q159, q164–q165, q177, q184 |
| `1810.04805v2` | BERT | q002–q003, q008, q014–q015, q018, q027, q056, q061, q066, q085–q086, q104, q123, q145, q178 |
| `2005.14165v4` | GPT-3 | q003, q006–q007, q016, q019, q027, q060–q061, q079, q088, q104, q145–q146, q157, q160, q172, q174, q183, q197 |
| `2005.11401v4` | RAG | q040, q042, q112, q133, q135, q139, q158, q187–q189, q193, q197–q198, q200 |
| `2309.07597v4` | BGE Embeddings | q073, q095, q139–q140, q143–q144, q153, q158, q162–q163, q181, q189, q191, q193 |

---

## Maintenance Notes

1. **Re-labeling after chunking changes:** If `config.yaml` chunking parameters change, chunk indices shift. Run the pipeline with `--ingest` first, then verify that `relevant_chunk_ids` still point to the correct content.

2. **Adding new queries:** Append to the JSON array with the next sequential `query_id` (e.g., `q201`). Ensure every new entry has all four fields.

3. **Validating the file:**
   ```bash
   python3 -c "import json; d=json.load(open('eval/labeled_pairs.json')); print(f'{len(d)} entries, {len(set(e[\"query_id\"] for e in d))} unique IDs')"
   ```

4. **Target metrics** (from CLAUDE.md):
   - Recall@5 > 90%
   - Precision@5 > 85%
   - MRR > 0.80
