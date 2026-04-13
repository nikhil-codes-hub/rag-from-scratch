"""
Interactive pipeline debugger — run each RAG stage step-by-step.

Usage:
    python debug_pipeline.py

This walks through every pipeline stage with verbose output so you can
inspect intermediate data at each step.
"""

# ── Step 0: Environment Setup ──────────────────────────────────────────────
print("=" * 70)
print("STEP 0: Environment Setup")
print("=" * 70)

from dotenv import load_dotenv
load_dotenv()

import os
import yaml
import numpy as np
import pickle
from pathlib import Path

# Suppress noisy warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

with open("config.yaml") as f:
    config = yaml.safe_load(f)

print(f"  Config loaded. Keys: {list(config.keys())}")
print(f"  LLM backend:       {config['llm']['backend']}")
print(f"  Embedding model:   {config['embeddings']['model']}")
print(f"  Chunking strategy: {config['chunking']['strategy']}")
print(f"  Index type:        {config['index']['type']}")
print(f"  Retriever k:       {config['retriever']['k']}")
print(f"  Reranker model:    {config['reranker']['model']}")
print(f"  Reranker top_n:    {config['reranker']['top_n']}")

# ── Step 1: Document Loading ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 1: Document Loading (ArxivLoader.load_local)")
print("=" * 70)

from loader.arxiv_loader import ArxivLoader, Document

loader = ArxivLoader(config)
print(f"  Data directory: {loader.data_dir}")
print(f"  PDF files found: {len(list(loader.data_dir.glob('*.pdf')))}")

# Load just 2 papers for debugging speed
pdf_files = sorted(loader.data_dir.glob("*.pdf"))[:2]
print(f"\n  Loading first 2 PDFs for debug: {[p.name for p in pdf_files]}")

docs = []
for pdf_path in pdf_files:
    doc_id = pdf_path.stem
    text = loader._parse_pdf(pdf_path)
    if text.strip():
        doc = Document(doc_id=doc_id, title=doc_id, text=text, metadata={"source": str(pdf_path)})
        docs.append(doc)

for doc in docs:
    print(f"\n  📄 Document: {doc.doc_id}")
    print(f"     Title:      {doc.title}")
    print(f"     Text length: {len(doc.text)} chars")
    print(f"     First 200 chars:")
    print(f"     {doc.text[:200]}...")

# ── Step 2: Chunking ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 2: Chunking (SentenceAwareChunker)")
print("=" * 70)

from chunking.chunker import get_chunker, Chunk

chunker = get_chunker(config)
print(f"  Chunker type: {type(chunker).__name__}")
print(f"  Max tokens per chunk: {config['chunking'].get('chunk_size', 400)}")

all_chunks = []
for doc in docs:
    chunks = chunker.chunk(doc)
    all_chunks.extend(chunks)
    print(f"\n  📄 {doc.doc_id} → {len(chunks)} chunks")
    for i, c in enumerate(chunks[:3]):
        print(f"     chunk[{i}]: id={c.chunk_id}, tokens={c.token_count}")
        print(f"              text[:100] = {c.text[:100]}...")
    if len(chunks) > 3:
        print(f"     ... and {len(chunks) - 3} more chunks")

print(f"\n  Total chunks: {len(all_chunks)}")

# ── Step 3: Embedding ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 3: Embedding (BGEEmbedder)")
print("=" * 70)

from embeddings.bge_embedder import BGEEmbedder

embedder = BGEEmbedder(config)
print(f"  Model: {embedder.model_name}")
print(f"  Batch size: {embedder.batch_size}")
print(f"  L2 normalize: {embedder.normalize}")
print(f"  Uses BGE query prefix: {embedder._use_query_prefix}")

# Embed the debug chunks
print(f"\n  Embedding {len(all_chunks)} chunks...")
embeddings = embedder.embed_documents(all_chunks)
print(f"  Embedding matrix shape: {embeddings.shape}")
print(f"  Embedding dtype: {embeddings.dtype}")
print(f"  L2 norm of first vector: {np.linalg.norm(embeddings[0]):.6f} (should be ~1.0)")
print(f"  Sample embedding[0][:10]: {embeddings[0][:10]}")

# Embed a query
test_query = "What is the transformer attention mechanism?"
print(f"\n  Embedding query: '{test_query}'")
query_vec = embedder.embed_query(test_query)
print(f"  Query vector shape: {query_vec.shape}")
print(f"  Query L2 norm: {np.linalg.norm(query_vec):.6f}")

# Manual cosine similarity
sims = embeddings @ query_vec
top5_idx = np.argsort(sims)[::-1][:5]
print(f"\n  Manual cosine similarity (top 5 chunks):")
for rank, idx in enumerate(top5_idx, 1):
    print(f"    [{rank}] {all_chunks[idx].chunk_id} — sim={sims[idx]:.4f}")
    print(f"         {all_chunks[idx].text[:80]}...")

# ── Step 4: FAISS Index ──────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 4: FAISS Index (FlatIndex — IndexFlatIP)")
print("=" * 70)

from index.faiss_index import get_index

index = get_index(config)
print(f"  Index type: {type(index).__name__}")

index.build(embeddings)
print(f"  Vectors indexed: {index.ntotal}")
print(f"  Dimension: {index._dim}")

# Search
print(f"\n  FAISS search for: '{test_query}'")
scores, indices = index.search(query_vec, k=5)
print(f"  Raw FAISS output:")
print(f"    scores  = {scores}")
print(f"    indices = {indices}")
print(f"\n  Mapped results:")
for rank, (idx, score) in enumerate(zip(indices, scores), 1):
    if idx >= 0:
        print(f"    [{rank}] idx={idx}, score={score:.4f}, chunk={all_chunks[idx].chunk_id}")

# ── Step 5: Retriever ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 5: Retriever (query → embed → FAISS search → RetrievedChunk)")
print("=" * 70)

from retriever.retriever import Retriever, RetrievedChunk

retriever = Retriever(index=index, chunks=all_chunks, embedder=embedder)
print(f"  Retriever created. Index size: {index.ntotal}, Chunks: {len(all_chunks)}")

retrieved = retriever.retrieve(test_query, k=5)
print(f"\n  Retrieved {len(retrieved)} chunks for: '{test_query}'")
for rc in retrieved:
    print(f"    [{rc.rank}] {rc.chunk.chunk_id} — score={rc.score:.4f}")
    print(f"         {rc.chunk.text[:80]}...")

# ── Step 6: Reranker ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 6: Cross-Encoder Reranker")
print("=" * 70)

from reranker.cross_encoder_reranker import CrossEncoderReranker

reranker = CrossEncoderReranker(config)
print(f"  Model: {reranker.model_name}")
print(f"  Default top_n: {reranker.top_n}")

print(f"\n  Reranking {len(retrieved)} chunks...")
reranked = reranker.rerank(test_query, retrieved, top_n=3)
print(f"  Reranked to top {len(reranked)}:")
for rc in reranked:
    print(f"    [{rc.rank}] {rc.chunk.chunk_id} — CE score={rc.score:.4f}")
    print(f"         {rc.chunk.text[:80]}...")

print("\n  Rank changes after reranking:")
for rc in reranked:
    # Find original rank
    orig = next((r for r in retrieved if r.chunk.chunk_id == rc.chunk.chunk_id), None)
    orig_rank = orig.rank if orig else "?"
    print(f"    {rc.chunk.chunk_id}: retrieval_rank={orig_rank} → reranked_rank={rc.rank}")

# ── Step 7: Generator ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 7: Generator (Prompt → LLM → Answer)")
print("=" * 70)

from generator.generator import Generator, PROMPT_TEMPLATE

generator = Generator(config)
print(f"  Backend: {generator.backend}")
print(f"  Azure deployment: {generator.azure_deployment}")

# Show the prompt that will be sent
context_str = generator._format_context(reranked)
prompt = PROMPT_TEMPLATE.format(context=context_str, query=test_query)
print(f"\n  Prompt length: {len(prompt)} chars")
print(f"  Prompt preview (first 500 chars):")
print("-" * 40)
print(prompt[:500])
print("-" * 40)
if len(prompt) > 500:
    print(f"  ... ({len(prompt) - 500} more chars)")

print(f"\n  Calling {generator.backend}...")
try:
    answer = generator.generate(test_query, reranked)
    print(f"\n  Answer:")
    print(f"  {answer.answer}")
    print(f"\n  Model used: {answer.model_used}")
    print(f"  Sources: {[rc.chunk.chunk_id for rc in answer.source_chunks]}")
except Exception as e:
    print(f"\n  ⚠️  Generation failed: {e}")
    print(f"  (This is expected if LLM credentials are not configured)")

# ── Summary ───────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("PIPELINE SUMMARY")
print("=" * 70)
print(f"""
  Documents loaded:  {len(docs)}
  Total chunks:      {len(all_chunks)}
  Embedding shape:   {embeddings.shape}
  Index vectors:     {index.ntotal}
  Retrieved (k=5):   {len(retrieved)} chunks
  Reranked (top 3):  {len(reranked)} chunks

  Data flow:
    PDF files
      → ArxivLoader._parse_pdf()  [pdfplumber: page-by-page text extraction]
      → _strip_references()       [regex: remove References section]
      → _normalize_whitespace()   [regex: dehyphenate, collapse spaces]
      = Document(doc_id, title, text, metadata)

    Document
      → SentenceAwareChunker      [NLTK sent_tokenize → greedy packing to ~400 tokens]
      = Chunk(chunk_id, doc_id, text, token_count, metadata)

    Chunks
      → BGEEmbedder               [SentenceTransformer → L2-normalized vectors]
      = np.ndarray (N, 384)       [384-dim for all-MiniLM-L6-v2]

    Embeddings
      → FlatIndex.build()         [faiss.IndexFlatIP — exact inner product search]
      = FAISS index on disk

    Query
      → BGEEmbedder.embed_query() [same model, with/without BGE prefix]
      → FlatIndex.search(k=10)    [cosine similarity ranking]
      = top-k RetrievedChunks

    RetrievedChunks
      → CrossEncoderReranker      [BAAI/bge-reranker-v2-m3 — joint query-doc scoring]
      = top-n RetrievedChunks (rescored, reordered)

    RerankedChunks
      → Generator._format_context()  [numbered passages with source titles]
      → PROMPT_TEMPLATE              [grounded answering instruction]
      → AzureOpenAI (gpt-4o)         [chat completion, temperature=0.1]
      = GeneratedAnswer(answer, source_chunks, model_used)
""")
