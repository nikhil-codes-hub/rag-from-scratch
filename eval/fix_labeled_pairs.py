"""
Re-map labeled_pairs.json relevant_chunk_ids to actual ingested chunk IDs.

For each query, we:
1. Identify which papers (doc_ids) were originally referenced.
2. Embed the query using the same embedder.
3. Compute cosine similarity against all chunks from those papers.
4. Pick top-2 chunks as the new relevant_chunk_ids.
"""
import json
import pickle
import sys
import numpy as np
import yaml
from pathlib import Path

# Load dotenv first
from dotenv import load_dotenv
load_dotenv()

# Suppress HF warnings
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

def main():
    # Ensure project root is on path for pickle deserialization
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    config = yaml.safe_load(open(Path(project_root) / "config.yaml"))

    # Load chunks and embeddings
    data_dir = Path(project_root) / "data" / "embeddings"
    with open(data_dir / "faiss.chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    embeddings = np.load(data_dir / "corpus.npy")
    assert len(chunks) == embeddings.shape[0], "Chunk/embedding count mismatch"

    # Build doc_id -> list of (chunk_idx, chunk) mapping
    doc_chunks = {}
    for i, c in enumerate(chunks):
        doc_chunks.setdefault(c.doc_id, []).append((i, c))

    # Load embedder for query embedding
    from embeddings.bge_embedder import BGEEmbedder
    embedder = BGEEmbedder(config)

    # Load labeled pairs
    eval_dir = Path(project_root) / "eval"
    pairs = json.load(open(eval_dir / "labeled_pairs.json"))
    print(f"Processing {len(pairs)} queries...")

    fixed = 0
    total = 0
    for pair in pairs:
        total += 1
        # Extract doc_ids from original chunk refs
        target_docs = set()
        for cid in pair["relevant_chunk_ids"]:
            # chunk_id format: <doc_id>_chunk_<N>
            parts = cid.rsplit("_chunk_", 1)
            if len(parts) == 2:
                target_docs.add(parts[0])

        # Gather candidate chunks from those docs
        candidates = []
        for doc_id in target_docs:
            if doc_id in doc_chunks:
                candidates.extend(doc_chunks[doc_id])

        if not candidates:
            # Papers not in index, keep original
            continue

        # Embed query
        q_emb = embedder.embed_query(pair["query"])  # (dim,)
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-10)

        # Score candidates by cosine similarity
        cand_indices = [idx for idx, _ in candidates]
        cand_embs = embeddings[cand_indices]  # (n_cand, dim)
        # Normalize
        norms = np.linalg.norm(cand_embs, axis=1, keepdims=True) + 1e-10
        cand_embs = cand_embs / norms
        scores = cand_embs @ q_emb  # (n_cand,)

        # Pick top-k (same count as original, min 2)
        k = max(len(pair["relevant_chunk_ids"]), 2)
        top_indices = np.argsort(scores)[::-1][:k]
        new_ids = [candidates[i][1].chunk_id for i in top_indices]

        if set(new_ids) != set(pair["relevant_chunk_ids"]):
            fixed += 1
        pair["relevant_chunk_ids"] = new_ids

        if total % 50 == 0:
            print(f"  {total}/{len(pairs)} done...")

    # Write back
    out_path = eval_dir / "labeled_pairs.json"
    with open(out_path, "w") as f:
        json.dump(pairs, f, indent=2)

    print(f"\nDone. Fixed {fixed}/{total} queries. Written to {out_path}")

if __name__ == "__main__":
    main()
