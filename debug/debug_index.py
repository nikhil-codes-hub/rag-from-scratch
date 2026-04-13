"""
Debug Stage 4: FAISS Index

Breakpoint suggestions:
  - index.build(embeddings)          → index construction
  - index.search(query_vec, k)       → FAISS search mechanics
  - index.save() / index.load()      → persistence

Set breakpoints in index/faiss_index.py at:
  - Line 58:  self._index = faiss.IndexFlatIP(d)     (index creation)
  - Line 59:  self._index.add(embeddings)             (vector insertion)
  - Line 101: q = self._ensure_float32(...)            (query prep)
  - Line 102: scores, indices = self._index.search(q)  (FAISS search)
"""
from dotenv import load_dotenv
load_dotenv()

import yaml
import numpy as np
from loader.arxiv_loader import ArxivLoader
from chunking.chunker import get_chunker
from embeddings.bge_embedder import BGEEmbedder
from index.faiss_index import FlatIndex, IVFIndex, get_index

# Prepare data
with open("config.yaml") as f:
    config = yaml.safe_load(f)

loader = ArxivLoader(config)
docs = loader.load_local()
chunker = get_chunker(config)
chunks = []
for doc in docs[:3]:
    chunks.extend(chunker.chunk(doc))

embedder = BGEEmbedder(config)
embeddings = embedder.embed_documents(chunks)
print(f"Embeddings: {embeddings.shape}")

# --- SET BREAKPOINT HERE → step into build() ---
index = get_index(config)
print(f"Index type: {type(index).__name__}")
index.build(embeddings)  # ← Step Into to see faiss.IndexFlatIP creation

print(f"Index size: {index.ntotal} vectors")
print(f"Dimension: {index._dim}")

# --- SET BREAKPOINT HERE → step into search() ---
query = "How does BERT use masked language modeling?"
query_vec = embedder.embed_query(query)
scores, indices = index.search(query_vec, k=5)  # ← Step Into to see FAISS search

print(f"\nSearch results for: '{query}'")
print(f"  Raw scores:  {scores}")
print(f"  Raw indices: {indices}")
for rank, (idx, score) in enumerate(zip(indices, scores), 1):
    if idx >= 0:
        print(f"  [{rank}] chunk={chunks[idx].chunk_id}, score={score:.4f}")

# --- Debug save/load ---
save_path = "data/embeddings/debug_faiss.index"
index.save(save_path)
print(f"\nSaved index to {save_path}")

# SET BREAKPOINT HERE → step into load()
index2 = FlatIndex()
index2.load(save_path)
print(f"Loaded index: {index2.ntotal} vectors")

# Verify search gives same results after reload
scores2, indices2 = index2.search(query_vec, k=5)
assert np.array_equal(indices, indices2), "Index reload changed results!"
print("Save/load verified — same results.")

# --- Bonus: try IVF index ---
print(f"\n--- IVF Index (approximate search) ---")
ivf = IVFIndex(nprobe=10)
ivf.build(embeddings)
ivf_scores, ivf_indices = ivf.search(query_vec, k=5)
print(f"IVF results (nprobe=10):")
for rank, (idx, score) in enumerate(zip(ivf_indices, ivf_scores), 1):
    if idx >= 0:
        print(f"  [{rank}] chunk={chunks[idx].chunk_id}, score={score:.4f}")

print("Done.")
