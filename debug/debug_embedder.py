"""
Debug Stage 3: Embedding

Breakpoint suggestions:
  - embedder.embed_documents(chunks)  → batch document embedding
  - embedder.embed_query(query)       → single query embedding (with/without prefix)
  - embedder._embed_texts()           → core encoding loop
  - embedder.load_or_compute()        → cache hit/miss logic

Set breakpoints in embeddings/bge_embedder.py at:
  - Line 58:  self._model = SentenceTransformer(...)  (model loading)
  - Line 66:  self._use_query_prefix = ...             (BGE prefix decision)
  - Line 85:  texts = [c.text for c in chunks]         (text extraction)
  - Line 98:  result = self._embed_texts(...)          (query embedding)
  - Line 125: if npy_path.exists() and ...             (cache check)
  - Line 155: if add_prefix:                           (prefix logic)
  - Line 158: embeddings = self._model.encode(...)     (actual model inference)
"""
from dotenv import load_dotenv
load_dotenv()

import yaml
import numpy as np
from loader.arxiv_loader import ArxivLoader
from chunking.chunker import get_chunker
from embeddings.bge_embedder import BGEEmbedder, BGE_QUERY_PREFIX

# Load config and prepare chunks
with open("config.yaml") as f:
    config = yaml.safe_load(f)

loader = ArxivLoader(config)
docs = loader.load_local()
chunker = get_chunker(config)
chunks = chunker.chunk(docs[0])  # just first doc
print(f"Chunks to embed: {len(chunks)}")

# --- SET BREAKPOINT HERE → step into __init__ to see model loading ---
embedder = BGEEmbedder(config)
print(f"Model: {embedder.model_name}")
print(f"Uses BGE query prefix: {embedder._use_query_prefix}")
print(f"Device: {embedder._model.device}")

# --- SET BREAKPOINT HERE → step into embed_documents() ---
doc_embeddings = embedder.embed_documents(chunks)
print(f"\nDocument embeddings shape: {doc_embeddings.shape}")
print(f"dtype: {doc_embeddings.dtype}")

# Verify L2 normalization
norms = np.linalg.norm(doc_embeddings, axis=1)
print(f"L2 norms — min: {norms.min():.6f}, max: {norms.max():.6f}, mean: {norms.mean():.6f}")

# --- SET BREAKPOINT HERE → step into embed_query() ---
query = "What is the transformer attention mechanism?"
query_vec = embedder.embed_query(query)
print(f"\nQuery embedding shape: {query_vec.shape}")
print(f"Query L2 norm: {np.linalg.norm(query_vec):.6f}")

# Manual cosine similarity
similarities = doc_embeddings @ query_vec
top3 = np.argsort(similarities)[::-1][:3]
print(f"\nTop 3 most similar chunks to query:")
for rank, idx in enumerate(top3, 1):
    print(f"  [{rank}] {chunks[idx].chunk_id} — cosine_sim={similarities[idx]:.4f}")
    print(f"       {chunks[idx].text[:80]}...")

# --- Debug cache mechanism ---
print(f"\nCache dir: {embedder.cache_dir}")
cache_hash = embedder._hash_chunks(chunks)
print(f"Corpus hash: {cache_hash[:16]}...")

# --- SET BREAKPOINT HERE → step into load_or_compute() to see cache logic ---
cached_embeddings = embedder.load_or_compute(chunks, cache_path="data/embeddings/debug_corpus.npy")
print(f"Cached embeddings shape: {cached_embeddings.shape}")

print("Done.")
