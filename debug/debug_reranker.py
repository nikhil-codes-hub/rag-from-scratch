"""
Debug Stage 6: Cross-Encoder Reranker

Breakpoint suggestions:
  - reranker.rerank(query, chunks)    → full rerank flow
  - pairs construction                → (query, passage) pair building
  - self._model.predict(pairs)        → cross-encoder inference
  - sorted() call                     → score-based resorting

Set breakpoints in reranker/cross_encoder_reranker.py at:
  - Line 78:  pairs = [(query, rc.chunk.text)...]  (pair construction)
  - Line 81:  ce_scores = self._model.predict(...)  (cross-encoder scoring)
  - Line 84:  scored = sorted(...)                  (score-based sorting)
  - Line 92:  for rank, (score, rc) in ...          (result rebuilding)
"""
from dotenv import load_dotenv
load_dotenv()

import yaml
from loader.arxiv_loader import ArxivLoader
from chunking.chunker import get_chunker
from embeddings.bge_embedder import BGEEmbedder
from index.faiss_index import get_index
from retriever.retriever import Retriever, RetrievedChunk
from reranker.cross_encoder_reranker import CrossEncoderReranker

# Build pipeline up to retrieval
with open("config.yaml") as f:
    config = yaml.safe_load(f)

loader = ArxivLoader(config)
docs = loader.load_local()
chunker = get_chunker(config)
chunks = []
for doc in docs[:5]:
    chunks.extend(chunker.chunk(doc))

embedder = BGEEmbedder(config)
embeddings = embedder.embed_documents(chunks)
index = get_index(config)
index.build(embeddings)
retriever = Retriever(index=index, chunks=chunks, embedder=embedder)

# Retrieve candidates
query = "What is the reparameterization trick in variational autoencoders?"
retrieved = retriever.retrieve(query, k=10)
print(f"Retrieved {len(retrieved)} chunks for reranking")
print(f"\nBefore reranking (bi-encoder scores):")
for rc in retrieved:
    print(f"  [{rc.rank}] {rc.chunk.chunk_id} — bi_score={rc.score:.4f}")

# --- SET BREAKPOINT HERE → step into CrossEncoderReranker.__init__() ---
reranker = CrossEncoderReranker(config)
print(f"\nReranker model: {reranker.model_name}")

# --- SET BREAKPOINT HERE → step into rerank() ---
reranked = reranker.rerank(query, retrieved, top_n=5)  # ← Step Into

print(f"\nAfter reranking (cross-encoder scores):")
for rc in reranked:
    print(f"  [{rc.rank}] {rc.chunk.chunk_id} — ce_score={rc.score:.4f}")
    print(f"       {rc.chunk.text[:80]}...")

# --- Show rank changes ---
print(f"\nRank movement:")
for rc in reranked:
    orig = next((r for r in retrieved if r.chunk.chunk_id == rc.chunk.chunk_id), None)
    orig_rank = orig.rank if orig else "?"
    direction = ""
    if orig and orig.rank > rc.rank:
        direction = f" ↑ promoted by {orig.rank - rc.rank}"
    elif orig and orig.rank < rc.rank:
        direction = f" ↓ demoted by {rc.rank - orig.rank}"
    elif orig:
        direction = " = same"
    print(f"  {rc.chunk.chunk_id}: {orig_rank} → {rc.rank}{direction}")

# --- Debug: inspect raw cross-encoder scores for all candidates ---
print(f"\nRaw CE scores for all {len(retrieved)} candidates:")
pairs = [(query, rc.chunk.text) for rc in retrieved]
all_scores = reranker._model.predict(pairs, show_progress_bar=False)
for score, rc in sorted(zip(all_scores, retrieved), key=lambda x: x[0], reverse=True):
    print(f"  {rc.chunk.chunk_id}: ce={score:.4f} (was bi={rc.score:.4f})")

print("Done.")
