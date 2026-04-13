# RAG Pipeline — Interview Explanation Guide

Use this to explain the project clearly in interviews. Each section maps to a pipeline stage with the "what", "why", and a concrete example.

---

## One-Liner

> "I built a production-grade RAG pipeline from scratch — no LangChain or LlamaIndex — over 84 arXiv ML papers, with a two-stage retrieval system (bi-encoder + cross-encoder reranker) and Azure OpenAI generation, evaluated on 200 hand-labeled query-document pairs."

---

## The Two Phases

### Ingestion (offline, run once)

```
PDF files → Parse → Chunk → Embed → Index
```

### Query (online, per question)

```
Question → Embed → Retrieve (top-k) → Rerank (top-n) → Generate (LLM) → Answer
```

---

## Step-by-Step Explanation

### Step 1: Document Loading

**What:** Parse PDFs into raw text using pdfplumber.

**Why pdfplumber?** arXiv papers have multi-column layouts. pdfplumber handles this better than PyMuPDF by letting you control tolerance for character grouping.

**What happens:**
1. Read each page of the PDF
2. Extract text with layout-aware tolerances (`x_tolerance=3, y_tolerance=3`)
3. Strip the References section (regex match on "References" / "Bibliography" headers)
4. Normalize whitespace: dehyphenate line breaks (`trans-\nformer` → `transformer`), collapse multiple spaces

**Example:**
```
Input:  data/papers/1706.03762v5.pdf (12 pages)
Output: Document(doc_id="1706.03762v5", title="Attention Is All You Need", text="...", 45,230 chars)
```

**Code:** `loader/arxiv_loader.py` → `ArxivLoader.load_local()`, `_parse_pdf()`, `_strip_references()`

---

### Step 2: Chunking

**What:** Split each document into overlapping chunks of ~400 tokens.

**Why chunk?** Embedding models have a token limit (~512 for MiniLM). Even if they didn't, shorter focused passages retrieve better than full documents — a 45K-char paper has many topics; a 400-token chunk is topically tight.

**Default strategy — SentenceAwareChunker:**
1. Split text into sentences using NLTK `sent_tokenize` (rule-based, no model)
2. Greedily pack consecutive sentences until adding the next one would exceed 400 tokens
3. The last sentence of each chunk repeats at the start of the next (1-sentence overlap for context continuity)

**Example:**
```
Sentences: [S0=10tok, S1=12tok, S2=9tok, S3=13tok, S4=12tok, S5=8tok]
max_tokens=35, overlap=1 sentence

Chunk 0: [S0, S1, S2]  = 31 tokens
Chunk 1: [S2, S3, S4]  = 34 tokens  ← S2 repeated from chunk 0
Chunk 2: [S4, S5]      = 20 tokens  ← S4 repeated from chunk 1
```

**Token counting:** All chunkers use `tiktoken` with the `cl100k_base` encoding — the same tokenizer used by GPT-4 and GPT-4o. This ensures chunk sizes are measured in the same token units the LLM consumes.

**Why not FixedSizeChunker?** It uses a sliding window of `chunk_size` tokens (default 512) with `overlap` tokens (default 50). The step is `chunk_size - overlap = 462` tokens.

```
Document: 1200 tokens, chunk_size=512, overlap=50, step=462

Chunk 0:  tokens[0   : 512]    (512 tokens)
Chunk 1:  tokens[462 : 974]    (512 tokens)
Chunk 2:  tokens[924 : 1200]   (276 tokens, last chunk)

Visually:
Chunk 0: [==========================|ooooo]
Chunk 1:                   [ooooo|==========================|ooooo]
Chunk 2:                                          [ooooo|============]
                                                                   ^ end
         |ooooo| = 50-token overlap between adjacent chunks
```

The problem: cuts can land mid-sentence — `"...computes a weighted sum of val"` / `"ues, where the weights..."` — this hurts both embedding quality and LLM generation.

**Why not SemanticChunker?** It embeds every sentence at chunk time (running the SentenceTransformer model per document). For 84 papers with thousands of sentences, this adds significant ingestion cost. SentenceAware gives clean sentence boundaries without any model inference.

**Code:** `chunking/chunker.py` → `SentenceAwareChunker.chunk()`

---

### Step 3: Embedding

**What:** Convert each chunk's text into a 384-dimensional dense vector.

**Model:** `sentence-transformers/all-MiniLM-L6-v2` — a distilled BERT model optimized for semantic similarity tasks.

**Key details:**
- Documents are embedded **without** any prefix
- Queries are embedded **with a BGE instruction prefix** only if the model is a BGE model (auto-detected by checking if `"bge"` is in the model name). Since we use `all-MiniLM-L6-v2` (not BGE), the prefix is disabled. The prefix is: `"Represent this sentence for searching relevant passages: "` — it was part of BGE's training recipe and improves accuracy for those specific models.
- All vectors are **L2-normalized** → dot product = cosine similarity
- Embeddings are cached to disk with a **SHA256 hash** of all chunk texts — if you add/remove papers, the cache auto-invalidates

**Example:**
```
"The transformer uses self-attention to model dependencies regardless of distance."
→ [0.048, -0.127, 0.014, ..., 0.053]  (384 floats, L2 norm = 1.0)
```

**Why L2 normalize?** FAISS `IndexFlatIP` computes inner product. On unit vectors, inner product equals cosine similarity. This lets us use the fastest FAISS index type while getting cosine similarity scores.

**Code:** `embeddings/bge_embedder.py` → `BGEEmbedder.embed_documents()`, `load_or_compute()`

**The Embedding Matrix — `(3907, 384)`:**

After embedding all chunks, the result is a NumPy matrix of shape `(3907, 384)` — **3,907 rows and 384 columns**. Each row is one chunk's embedding vector, and each column is one dimension of the 384-dimensional vector space.

```
                    384 columns (one float per dimension)
               ┌──────────────────────────────────────────┐
 chunk_0       │  0.048  -0.127   0.014  ...   0.053      │  ← row 0
 chunk_1       │  0.031   0.095  -0.042  ...  -0.018      │  ← row 1
 chunk_2       │ -0.067   0.011   0.089  ...   0.036      │  ← row 2
   ...         │   ...     ...     ...   ...    ...        │
 chunk_3906    │  0.022  -0.054   0.071  ...   0.044      │  ← row 3906
               └──────────────────────────────────────────┘
```

- **3,907** = total number of text chunks produced from 84 papers
- **384** = embedding dimension of the `all-MiniLM-L6-v2` model
- Every value is a float32; every row has L2 norm = 1.0

This entire matrix is passed to `FlatIndex.build()`, which calls `n, d = embeddings.shape` (n=3907, d=384) and loads all vectors into the FAISS index for similarity search.

---

### Step 4: FAISS Indexing

**What:** Store all 3,907 chunk embeddings in a FAISS index for fast similarity search.

**Index type:** `IndexFlatIP` (Flat Index with Inner Product) — brute-force exact search.

**Index type comparison:**

| | Flat (IndexFlatIP) | IVF (IndexIVFFlat) | HNSW (not implemented) |
|---|---|---|---|
| **Search** | Exact brute-force | Approximate (cell-based) | Approximate (graph-based) |
| **Complexity** | O(N) per query | O(N/nlist × nprobe) | O(log N) per query |
| **Training** | None | Requires kmeans training | None (builds graph at insert) |
| **Memory** | N × D | N × D + centroids | N × D + graph edges (~1.5–2×) |
| **Sweet spot** | < 10K vectors | 10K–1M vectors | 10K–100M vectors |
| **Recall** | 100% (exact) | 90–99% (tunable via nprobe) | 95–99% (tunable via efSearch) |

**Why Flat?** At ~4K vectors, brute-force takes **<1ms per query** — exact search with 100% recall and zero overhead. IVF is implemented for future scaling. HNSW could be added but offers no benefit at this corpus size.

**Code:** `index/faiss_index.py` → `FlatIndex.build()`, `FlatIndex.search()`

---

### Step 5: Retrieval (Bi-Encoder)

**What:** Embed the user's query with the same model, find the top-k nearest chunks by cosine similarity.

**How:**
1. `embed_query("What is attention?")` → 384-dim vector
2. `faiss_index.search(query_vec, k=10)` → returns top-10 indices + scores
3. Map indices back to Chunk objects → `RetrievedChunk(chunk, score, rank)`

**Key insight — the bi-encoder limitation:**
The query and each chunk are encoded **independently** through separate forward passes. They never see each other. The model compresses each into a 384-dim vector and compares via dot product. This is:
- **Fast:** search all 3,907 chunks in <1ms
- **Limited:** can miss nuance — "ELBO" in the query might not match "evidence lower bound" in the chunk because the vector representations are lossy

**Code:** `retriever/retriever.py` → `Retriever.retrieve()`

---

### Step 6: Reranking (Cross-Encoder)

**What:** Rescore the top-k candidates with a more powerful model that reads query and chunk together.

**Model:** `BAAI/bge-reranker-v2-m3` — a cross-encoder fine-tuned for relevance scoring.

**How it differs from the bi-encoder:**

| | Bi-Encoder (Step 5) | Cross-Encoder (Step 6) |
|---|---|---|
| Input | Query alone, Chunk alone | `[CLS] Query [SEP] Chunk [SEP]` together |
| Attention | Self-attention within each text | Full cross-attention: query tokens attend to chunk tokens |
| Output | Two vectors → dot product | Single relevance score |
| Speed | <1ms for 3,907 chunks | ~200ms for 10 pairs |
| Accuracy | Good | Much better |

**Why two stages instead of just cross-encoder?**
Cross-encoder on all 3,907 chunks = 3,907 forward passes ≈ 30 seconds per query. Instead:
1. Bi-encoder retrieves 10 candidates in <1ms (cheap, searches everything)
2. Cross-encoder rescores just those 10 in ~200ms (expensive, but only 10 pairs)

**Real example from testing:**
```
Before reranking (bi-encoder):            After reranking (cross-encoder):
  [1] chunk_A — score 0.42                  [1] chunk_C — CE score 2.84  (was #5!)
  [2] chunk_B — score 0.38                  [2] chunk_A — CE score 1.92
  [3] chunk_D — score 0.35                  [3] chunk_B — CE score 1.45
  [4] chunk_E — score 0.33
  [5] chunk_C — score 0.31  ← promoted!
```

The cross-encoder caught that chunk_C was actually the most relevant — the bi-encoder missed it because it could only compare compressed representations.

**Important limitation:** Reranking **cannot improve recall** — it only reorders the top-k candidates already retrieved. If a relevant chunk wasn't in the top-k from the bi-encoder, the reranker will never see it. This is why retrieval quality (Step 5) is the foundation — the reranker can only polish what was already found.

**Code:** `reranker/cross_encoder_reranker.py` → `CrossEncoderReranker.rerank()`

---

### Step 7: Generation (LLM)

**What:** Format the top-n reranked chunks into a prompt, send to Azure OpenAI GPT-4o, return a grounded answer with source citations.

**Prompt template:**
```
You are a research assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't know."
Always cite the source paper title.

Context:
[1] The Transformer architecture replaces recurrence entirely with self-attention...
[Source: Attention Is All You Need]

[2] Multi-head attention allows the model to jointly attend to information...
[Source: Attention Is All You Need]

Question: What is the transformer attention mechanism?
Answer:
```

**Why "say I don't know"?** This is the **grounding instruction** — it prevents hallucination. Without it, GPT-4o would happily answer from its training data, defeating the purpose of RAG. With it, the answer is strictly bounded by the retrieved context.

**Auth:** Azure AD token authentication using service principal (`ClientSecretCredential` → `get_bearer_token_provider`), with fallback to API key auth.

**Code:** `generator/generator.py` → `Generator.generate()`, `_call_azure_openai()`

---

## Evaluation

**Philosophy:** Retrieval quality is measured **before** generation. A RAG system with poor retrieval cannot be fixed by a better LLM.

**Dataset:** 200 manually labeled (query, relevant_chunk_ids) pairs across 84 papers.

**Results:**

| Metric | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| Precision@k | 0.440 | 0.337 | 0.236 | 0.140 |
| Recall@k | 0.219 | 0.503 | 0.588 | 0.694 |
| MRR | 0.440 | 0.519 | 0.534 | 0.547 |

### Precision@k — "How many retrieved chunks are actually relevant?"

```
Precision@k = (number of relevant chunks in top-k) / k
```

**Example** for a single query with `k=5`:
```
Retrieved:  [chunk_A, chunk_B, chunk_C, chunk_D, chunk_E]
Relevant:   {chunk_A, chunk_C}  (from labeled_pairs.json)

Hits in top-5: chunk_A (✓), chunk_B (✗), chunk_C (✓), chunk_D (✗), chunk_E (✗)
Precision@5 = 2/5 = 0.40
```

The final number (0.236 at k=5) is the average across all 200 queries — on average, ~1.2 out of 5 retrieved chunks are relevant.

**Why it drops as k increases:** You're retrieving more chunks, but the extra ones are less likely to be relevant — the denominator grows faster than the numerator.

### Recall@k — "How many of the relevant chunks did we find?"

```
Recall@k = (number of relevant chunks in top-k) / (total number of relevant chunks)
```

**Example** for a query with 3 relevant chunks:
```
Retrieved top-5:  [chunk_A, chunk_B, chunk_C, chunk_D, chunk_E]
All relevant:     {chunk_A, chunk_C, chunk_F}  (3 chunks labeled in ground truth)

Found: chunk_A (✓), chunk_C (✓) → 2 out of 3
Recall@5 = 2/3 = 0.667
```

The number 0.588 at k=5 means on average we find ~59% of all relevant chunks in the top 5. At k=10, we find ~69%.

**Why it increases as k increases:** Retrieving more chunks gives more chances to find all relevant ones.

### MRR (Mean Reciprocal Rank) — "How quickly do we find the first relevant chunk?"

MRR answers: **"How far down the list does the user have to look to find the first relevant result?"**

```
For a single query:
  Reciprocal Rank (RR) = 1 / (position of the first relevant result)

For N queries:
  MRR = (RR₁ + RR₂ + ... + RRₙ) / N
```

**Detailed example with 5 queries:**

| Query | Retrieved (first 5) | Relevant | First hit | RR |
|---|---|---|---|---|
| "What is self-attention?" | [A✓, B, C, D, E] | {A, F} | rank 1 | 1/1 = **1.000** |
| "How does BERT do MLM?" | [X, Y, Z✓, W, V] | {Z, W} | rank 3 | 1/3 = **0.333** |
| "What is batch norm?" | [P, Q✓, R, S, T] | {Q} | rank 2 | 1/2 = **0.500** |
| "Explain the ELBO" | [M, N, O, L, K✓] | {K} | rank 5 | 1/5 = **0.200** |
| "What is quantum computing?" | [D, E, F, G, H] | {ZZ} | never | **0.000** |

```
MRR = (1.000 + 0.333 + 0.500 + 0.200 + 0.000) / 5 = 0.407
```

**How to interpret MRR values:**

| MRR | Meaning |
|---|---|
| 1.0 | First relevant result is always rank 1 (perfect) |
| 0.5 | First relevant result is typically around rank 2 |
| 0.33 | First relevant result is typically around rank 3 |
| 0.0 | No relevant results ever found |

**Our pipeline's MRR = 0.534** means the first relevant chunk appears at approximately rank 1/0.534 ≈ 1.87 on average — somewhere between rank 1 and rank 2.

**Why MRR matters vs Precision/Recall:**
- **Precision@k** tells you how many of the retrieved results are useful
- **Recall@k** tells you how many of the relevant results you found
- **MRR** tells you **how quickly the user sees the first useful result** — critical for user experience

**Note:** MRR@k=1 equals Precision@k=1 (both 0.440). At k=1, you retrieve exactly 1 chunk — if it's relevant: Precision=1, RR=1; if not: both are 0. As k increases, MRR grows slowly (0.440 → 0.547) because it only cares about the first hit — finding something at rank 8 only adds 1/8 = 0.125 to the average.

---

## Design Decisions to Highlight in Interview

1. **No frameworks** — every component written from scratch to demonstrate understanding of internals
2. **Two-stage retrieval** — bi-encoder for speed + cross-encoder for accuracy, same pattern used in production search systems (Google, Bing, Elasticsearch)
3. **Three chunking strategies** — implemented and compared, chose sentence-aware as the best speed/quality tradeoff
4. **Evaluation-first** — 200 labeled pairs created before tuning, retrieval metrics measured before generation
5. **Azure AD auth** — production-grade authentication using service principal, not just API keys
6. **Cache-aware** — embeddings cached with content hashing, FAISS index persisted to disk, no re-computation on restart
7. **Grounded generation** — explicit "say I don't know" instruction prevents hallucination

---

## Common Interview Questions

**Q: Why not use LangChain/LlamaIndex?**
> They abstract away the mechanics. This project was built to understand every decision — how chunking affects retrieval, how L2 normalization enables cosine similarity via inner product, why cross-encoders outperform bi-encoders at the cost of speed.

**Q: Why sentence-aware chunking over semantic chunking?**
> Semantic chunking runs the embedding model on every sentence at chunk time — expensive for 84 papers. Sentence-aware gives clean sentence boundaries using a rule-based tokenizer (NLTK) with zero model cost. The quality difference is marginal because the bi-encoder + cross-encoder downstream already handles semantic matching.

**Q: Why FAISS Flat index instead of HNSW?**
> At ~4K vectors, brute-force is <1ms. HNSW adds graph construction overhead and 2× memory for zero speed benefit. IVF is implemented for future scaling, and HNSW could be added as a third option when the corpus grows beyond 100K.

**Q: How do you prevent hallucination?**
> The prompt explicitly instructs: "Answer using ONLY the provided context. If the answer is not in the context, say I don't know." In testing, GPT-4o correctly responded "I don't know" when asked about transformers with only VAE/GAN papers in context.

**Q: Does it use hybrid search?**
> No — the current pipeline uses **dense-only** retrieval (bi-encoder + FAISS). Hybrid search would combine dense retrieval with a sparse method like BM25 (keyword matching via TF-IDF), fusing scores using Reciprocal Rank Fusion (RRF). This would help with exact-term matching (e.g., "BERT" or "Adam optimizer") and rare technical terms that dense models can miss. The cross-encoder reranker partially compensates, but it can only reorder what the dense retriever already found.

**Q: What would you improve?**
> - **Hybrid search** (BM25 + dense + RRF) for better exact-term matching
> - HNSW index for scaling to millions of chunks
> - Chunk-level metadata filtering (by paper date, category)
> - Streaming generation for lower time-to-first-token
> - Query expansion / HyDE for better retrieval on vague queries
