"""
Debug Stage 5: Retriever

Breakpoint suggestions:
  - Retriever.__init__()              → alignment check (index.ntotal == len(chunks))
  - retriever.retrieve(query, k)      → full retrieve flow
  - embed_query()                     → query vectorization
  - index.search()                    → FAISS lookup
  - RetrievedChunk construction       → score/rank assignment

Set breakpoints in retriever/retriever.py at:
  - Line 53:  if index.ntotal != len(chunks)  (alignment validation)
  - Line 76:  query_vec = self._embedder...    (query embedding)
  - Line 79:  scores, indices = self._index... (FAISS search)
  - Line 83:  for rank, (idx, score) in ...    (result mapping loop)
  - Line 87:  results.append(...)              (RetrievedChunk creation)
"""
from dotenv import load_dotenv
load_dotenv()

import yaml
from loader.arxiv_loader import ArxivLoader
from chunking.chunker import get_chunker
from embeddings.bge_embedder import BGEEmbedder
from index.faiss_index import get_index
from retriever.retriever import Retriever, RetrievedChunk

# Prepare pipeline up to retriever
with open("config.yaml") as f:
    config = yaml.safe_load(f)

loader = ArxivLoader(config)
docs = loader.load_local()
chunker = get_chunker(config)
chunks = []
for doc in docs[:5]:  # 5 docs for reasonable coverage
    chunks.extend(chunker.chunk(doc))

embedder = BGEEmbedder(config)
embeddings = embedder.embed_documents(chunks)
index = get_index(config)
index.build(embeddings)

print(f"Ready: {len(chunks)} chunks, {index.ntotal} vectors")

# --- SET BREAKPOINT HERE → step into Retriever.__init__() ---
retriever = Retriever(index=index, chunks=chunks, embedder=embedder)

# --- SET BREAKPOINT HERE → step into retrieve() ---
query = "What is variational inference?"
results = retriever.retrieve(query, k=10)  # ← Step Into for full flow

print(f"\nQuery: '{query}'")
print(f"Retrieved {len(results)} chunks:")
for rc in results:
    print(f"  [{rc.rank}] {rc.chunk.chunk_id}")
    print(f"       score={rc.score:.4f}")
    print(f"       doc={rc.chunk.doc_id}")
    print(f"       text[:60]={rc.chunk.text[:60]}...")

# --- Debug edge cases ---
print("\n--- Edge case: k > index size ---")
big_k = retriever.retrieve(query, k=9999)
print(f"  Requested k=9999, got {len(big_k)} results (capped to index size)")

print("\n--- Multiple queries ---")
queries = [
    "What is the reparameterization trick?",
    "How do generative adversarial networks work?",
    "What is batch normalization?",
]
for q in queries:
    results = retriever.retrieve(q, k=3)
    top = results[0] if results else None
    print(f"  '{q[:50]}...'")
    print(f"    → top: {top.chunk.chunk_id} (score={top.score:.4f})" if top else "    → no results")

print("Done.")
