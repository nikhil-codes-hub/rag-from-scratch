"""
Debug Stage 2: Chunking

Breakpoint suggestions:
  - chunker.chunk(doc)               → entry point for chunking a document
  - SentenceAwareChunker line 171    → sentence tokenization
  - SentenceAwareChunker line 184    → inner loop packing sentences
  - SentenceAwareChunker line 186    → token limit check (break condition)
  - _make_chunk()                    → chunk_id construction

Set breakpoints in chunking/chunker.py at:
  - Line 171: sentences = self._sent_tokenize(...)  (sentence splitting)
  - Line 186: if running_count + len(s_tokens)...   (token limit decision)
  - Line 201: chunk_text = " ".join(...)            (chunk assembly)
  - Line 79:  chunk_id=f"{doc.doc_id}_chunk_{idx}"  (chunk ID format)
"""
from dotenv import load_dotenv
load_dotenv()

import yaml
from loader.arxiv_loader import ArxivLoader, Document
from chunking.chunker import get_chunker, Chunk, SentenceAwareChunker

# Load config
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# Load one document
loader = ArxivLoader(config)
docs = loader.load_local()
doc = docs[0]
print(f"Document: {doc.doc_id}, text length: {len(doc.text)} chars")

# --- SET BREAKPOINT HERE → step into get_chunker() to see factory ---
chunker = get_chunker(config)
print(f"Chunker type: {type(chunker).__name__}")

# --- SET BREAKPOINT HERE → step into chunk() ---
chunks = chunker.chunk(doc)  # ← Step Into (F11) to trace sentence splitting + packing
print(f"Produced {len(chunks)} chunks")

# Inspect chunk details
for i, chunk in enumerate(chunks):
    print(f"\n  chunk[{i}]: {chunk.chunk_id}")
    print(f"    tokens:     {chunk.token_count}")
    print(f"    meta start: {chunk.metadata.get('chunk_start')}")
    print(f"    meta end:   {chunk.metadata.get('chunk_end')}")
    print(f"    text[:80]:  {chunk.text[:80]}")

# --- Debug token counting ---
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")

first_chunk = chunks[0]
actual_tokens = len(enc.encode(first_chunk.text))
print(f"\nToken verification for {first_chunk.chunk_id}:")
print(f"  Reported: {first_chunk.token_count}")
print(f"  Actual:   {actual_tokens}")

# --- Debug sentence boundaries ---
import nltk
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

sentences = nltk.sent_tokenize(doc.text)
print(f"\nTotal sentences in doc: {len(sentences)}")
for i, s in enumerate(sentences[:5]):
    tokens = len(enc.encode(s))
    print(f"  sent[{i}]: {tokens} tokens — {s[:60]}...")

print("Done.")
