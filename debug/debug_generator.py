"""
Debug Stage 7: Generator (LLM Call)

Breakpoint suggestions:
  - generator.generate(query, chunks)  → full generation flow
  - _format_context()                  → prompt context building
  - PROMPT_TEMPLATE.format()           → final prompt assembly
  - _call_azure_openai()               → Azure OpenAI API call
  - ClientSecretCredential()           → Azure AD auth flow

Set breakpoints in generator/generator.py at:
  - Line 91:  context_str = self._format_context(...)  (context formatting)
  - Line 92:  prompt = PROMPT_TEMPLATE.format(...)      (prompt assembly)
  - Line 100: answer_text = self._call_azure_openai(...)  (LLM call dispatch)
  - Line 196: endpoint = os.environ.get(...)            (env var reading)
  - Line 205: if tenant_id and client_id...             (auth mode decision)
  - Line 213: credential = ClientSecretCredential(...)  (AD credential)
  - Line 240: response = client.chat.completions...     (actual API call)
"""
from dotenv import load_dotenv
load_dotenv()

import os
import yaml
from loader.arxiv_loader import ArxivLoader
from chunking.chunker import get_chunker
from embeddings.bge_embedder import BGEEmbedder
from index.faiss_index import get_index
from retriever.retriever import Retriever
from reranker.cross_encoder_reranker import CrossEncoderReranker
from generator.generator import Generator, GeneratedAnswer, PROMPT_TEMPLATE

# Build full pipeline up to generation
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
reranker = CrossEncoderReranker(config)

# Retrieve and rerank
query = "What is the evidence lower bound (ELBO)?"
retrieved = retriever.retrieve(query, k=10)
reranked = reranker.rerank(query, retrieved, top_n=3)

print(f"Context chunks for generation:")
for rc in reranked:
    print(f"  [{rc.rank}] {rc.chunk.chunk_id} — {rc.chunk.text[:60]}...")

# --- SET BREAKPOINT HERE → step into Generator.__init__() ---
generator = Generator(config)
print(f"\nGenerator backend: {generator.backend}")
print(f"Azure deployment: {generator.azure_deployment}")
print(f"Azure API version: {generator.azure_api_version}")

# --- Debug: inspect prompt before sending ---
context_str = generator._format_context(reranked)
prompt = PROMPT_TEMPLATE.format(context=context_str, query=query)
print(f"\n--- FULL PROMPT ({len(prompt)} chars) ---")
print(prompt)
print("--- END PROMPT ---")

# --- Debug: check environment variables ---
print(f"\nAzure env vars:")
print(f"  AZURE_OPENAI_ENDPOINT:  {'SET' if os.environ.get('AZURE_OPENAI_ENDPOINT') else 'MISSING'}")
print(f"  AZURE_TENANT_ID:        {'SET' if os.environ.get('AZURE_TENANT_ID') else 'MISSING'}")
print(f"  AZURE_CLIENT_ID:        {'SET' if os.environ.get('AZURE_CLIENT_ID') else 'MISSING'}")
print(f"  AZURE_CLIENT_SECRET:    {'SET' if os.environ.get('AZURE_CLIENT_SECRET') else 'MISSING'}")
print(f"  AZURE_OPENAI_API_KEY:   {'SET' if os.environ.get('AZURE_OPENAI_API_KEY') else 'MISSING'}")

# --- SET BREAKPOINT HERE → step into generate() → _call_azure_openai() ---
try:
    answer = generator.generate(query, reranked)  # ← Step Into for LLM call
    print(f"\n--- ANSWER ---")
    print(answer.answer)
    print(f"\nModel: {answer.model_used}")
    print(f"Sources: {[rc.chunk.chunk_id for rc in answer.source_chunks]}")
except Exception as e:
    print(f"\nGeneration failed: {e}")

print("Done.")
