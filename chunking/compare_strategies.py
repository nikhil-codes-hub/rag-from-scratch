"""
Chunking strategy comparison script.

Runs all three chunkers on the same set of documents and prints a comparison
table of: chunk count, avg token size, and token size distribution (p25/p50/p75).

Usage::

    python -m chunking.compare_strategies --docs 5
    python -m chunking.compare_strategies --arxiv-ids 1706.03762 1810.04805

This generates the experiment writeup data referenced in the README.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

# Allow running as a script from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from chunking.chunker import FixedSizeChunker, SentenceAwareChunker, SemanticChunker
from loader.arxiv_loader import ArxivLoader, Document

logging.basicConfig(level=logging.WARNING)


def compute_stats(chunks) -> dict:
    token_counts = [c.token_count for c in chunks]
    arr = np.array(token_counts)
    return {
        "count": len(chunks),
        "avg": float(arr.mean()),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "min": int(arr.min()),
        "max": int(arr.max()),
    }


def print_comparison(results: dict) -> None:
    header = f"{'Strategy':<22} {'Chunks':>8} {'Avg':>8} {'p25':>8} {'p50':>8} {'p75':>8} {'Min':>8} {'Max':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for strategy, stats in results.items():
        print(
            f"{strategy:<22} "
            f"{stats['count']:>8} "
            f"{stats['avg']:>8.1f} "
            f"{stats['p25']:>8.1f} "
            f"{stats['p50']:>8.1f} "
            f"{stats['p75']:>8.1f} "
            f"{stats['min']:>8} "
            f"{stats['max']:>8}"
        )
    print("=" * len(header))


def main():
    parser = argparse.ArgumentParser(
        description="Compare FixedSize, SentenceAware, and Semantic chunking strategies."
    )
    parser.add_argument(
        "--docs", type=int, default=5,
        help="Number of papers to load from arXiv (default: 5)"
    )
    parser.add_argument(
        "--arxiv-ids", nargs="+", metavar="ID",
        help="Specific arXiv IDs to compare on (overrides --docs)"
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml (default: config.yaml)"
    )
    parser.add_argument(
        "--skip-semantic", action="store_true",
        help="Skip SemanticChunker (slow — requires BGE inference)"
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    loader = ArxivLoader(config)

    # Load documents
    if args.arxiv_ids:
        docs = []
        for arxiv_id in args.arxiv_ids:
            doc = loader.load_single(arxiv_id)
            if doc:
                docs.append(doc)
            else:
                print(f"Warning: could not load {arxiv_id}")
    else:
        docs = loader.load(max_results=args.docs)

    if not docs:
        print("No documents loaded. Exiting.")
        sys.exit(1)

    print(f"\nLoaded {len(docs)} document(s).")

    # Run each strategy
    strategies = {
        "FixedSize (512/50)": FixedSizeChunker(chunk_size=512, overlap=50),
        "SentenceAware (400)": SentenceAwareChunker(max_tokens=400),
    }
    if not args.skip_semantic:
        strategies["Semantic (cos>0.75)"] = SemanticChunker(
            threshold=config.get("chunking", {}).get("semantic_threshold", 0.75),
            embedding_model=config.get("embeddings", {}).get("model", "BAAI/bge-base-en-v1.5"),
        )

    results = {}
    for name, chunker in strategies.items():
        print(f"\nRunning {name}...")
        all_chunks = []
        for doc in docs:
            all_chunks.extend(chunker.chunk(doc))
        results[name] = compute_stats(all_chunks)
        print(f"  → {results[name]['count']} chunks")

    print_comparison(results)


if __name__ == "__main__":
    main()
