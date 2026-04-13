"""
Debug Stage: Retrieval Evaluation

Breakpoint suggestions:
  - Evaluator.__init__()               → labeled pairs loading
  - evaluator.evaluate_pipeline()      → evaluation loop
  - precision/recall/mrr computation   → metric calculation

Set breakpoints in eval/evaluator.py at:
  - Evaluator.__init__  → loading labeled pairs JSON
  - evaluate_pipeline   → per-query eval loop
"""
from dotenv import load_dotenv
load_dotenv()

import json
import yaml
import pickle
from pathlib import Path
from pipeline import RAGPipeline
from eval.evaluator import Evaluator

# Load full pipeline with saved index
with open("config.yaml") as f:
    config = yaml.safe_load(f)

pipeline = RAGPipeline(config)
pipeline.load_index("data/embeddings/faiss.index")
print(f"Pipeline loaded: {len(pipeline._chunks)} chunks, {pipeline.index.ntotal} vectors")

# --- SET BREAKPOINT HERE → step into Evaluator.__init__() ---
evaluator = Evaluator("eval/labeled_pairs.json")

# --- SET BREAKPOINT HERE → step into evaluate_pipeline() ---
results = evaluator.evaluate_pipeline(
    pipeline=pipeline.retrieve_only,
    k=5,
)

print(f"\nRetrieval metrics (k=5):")
for metric, value in results.items():
    print(f"  {metric}: {value}")

# --- Debug: inspect a single query evaluation ---
pairs = json.load(open("eval/labeled_pairs.json"))
sample = pairs[0]
print(f"\n--- Single query debug ---")
print(f"Query: {sample['query']}")
print(f"Expected chunks: {sample['relevant_chunk_ids']}")

retrieved = pipeline.retrieve_only(sample['query'], k=5)
retrieved_ids = [rc.chunk.chunk_id for rc in retrieved]
print(f"Retrieved chunks: {retrieved_ids}")

expected = set(sample['relevant_chunk_ids'])
found = expected & set(retrieved_ids)
print(f"Matches: {found}")
print(f"Precision@5: {len(found) / 5}")
print(f"Recall@5: {len(found) / len(expected) if expected else 0}")

# Find rank of first match (MRR)
for rc in retrieved:
    if rc.chunk.chunk_id in expected:
        print(f"First match at rank {rc.rank} → RR = {1/rc.rank:.4f}")
        break
else:
    print("No match found → RR = 0")

print("Done.")
