"""
Retrieval evaluation framework.

Metrics implemented from scratch (no sklearn, no RAGAS dependency here):
- Precision@K:  fraction of retrieved chunks at rank ≤ K that are relevant.
- Recall@K:     fraction of relevant chunks that appear in top-K results.
- MRR:          Mean Reciprocal Rank — measures rank of the first relevant result.

All metrics accept sets of string IDs (chunk_ids or doc_ids) so they work
for both chunk-level and document-level evaluation.

Usage::

    evaluator = Evaluator("eval/labeled_pairs.json")
    metrics = evaluator.evaluate_pipeline(pipeline=retriever.retrieve, k=5)
    print(metrics)
    # {'precision@5': 0.87, 'recall@5': 0.92, 'mrr': 0.81, 'n_queries': 200}
"""

import json
import logging
from pathlib import Path
from typing import Callable

from retriever.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Evaluates retrieval quality against a labeled query-document dataset.

    The labeled dataset is a JSON file with the schema::

        [
          {
            "query_id": "q001",
            "query": "What is the transformer attention mechanism?",
            "relevant_chunk_ids": ["1706.03762_chunk_3", "1706.03762_chunk_5"]
          },
          ...
        ]
    """

    def __init__(self, labeled_pairs_path: str) -> None:
        """
        Args:
            labeled_pairs_path: path to labeled_pairs.json.
        """
        path = Path(labeled_pairs_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Labeled pairs not found at {path}. "
                "Create eval/labeled_pairs.json with (query, relevant_chunk_ids) pairs."
            )
        with path.open() as f:
            self._pairs: list[dict] = json.load(f)
        logger.info("Loaded %d labeled query pairs from %s", len(self._pairs), path)

    # ------------------------------------------------------------------
    # Core metrics (static — usable standalone)
    # ------------------------------------------------------------------

    @staticmethod
    def precision_at_k(
        retrieved_ids: list[str], relevant_ids: set[str], k: int
    ) -> float:
        """
        Fraction of the top-k retrieved items that are relevant.

        Args:
            retrieved_ids: ordered list of retrieved chunk_ids (best first).
            relevant_ids:  set of chunk_ids marked relevant for this query.
            k:             cutoff rank.

        Returns:
            Precision@K in [0, 1].
        """
        if k <= 0:
            return 0.0
        top_k = retrieved_ids[:k]
        hits = sum(1 for r in top_k if r in relevant_ids)
        return hits / k

    @staticmethod
    def recall_at_k(
        retrieved_ids: list[str], relevant_ids: set[str], k: int
    ) -> float:
        """
        Fraction of relevant items that appear in the top-k results.

        Args:
            retrieved_ids: ordered list of retrieved chunk_ids (best first).
            relevant_ids:  set of chunk_ids marked relevant for this query.
            k:             cutoff rank.

        Returns:
            Recall@K in [0, 1]. Returns 1.0 if relevant_ids is empty.
        """
        if not relevant_ids:
            return 1.0
        top_k = set(retrieved_ids[:k])
        hits = len(top_k & relevant_ids)
        return hits / len(relevant_ids)

    @staticmethod
    def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
        """
        Reciprocal Rank for this query.

        Returns 1/rank of the first relevant result. Returns 0 if no relevant
        result is found in the list.

        Args:
            retrieved_ids: ordered list of retrieved chunk_ids (best first).
            relevant_ids:  set of chunk_ids marked relevant for this query.

        Returns:
            Reciprocal rank in (0, 1].
        """
        for rank, chunk_id in enumerate(retrieved_ids, start=1):
            if chunk_id in relevant_ids:
                return 1.0 / rank
        return 0.0

    # ------------------------------------------------------------------
    # Pipeline evaluation
    # ------------------------------------------------------------------

    def evaluate_pipeline(
        self,
        pipeline: Callable[[str, int], list[RetrievedChunk]],
        k: int = 5,
    ) -> dict:
        """
        Run retrieval for every labeled query and aggregate metrics.

        Args:
            pipeline: callable(query: str, k: int) → List[RetrievedChunk].
                      Can be retriever.retrieve or reranker-wrapped retrieve.
            k:        retrieval cutoff (default 5).

        Returns:
            Dict with keys: precision@K, recall@K, mrr, n_queries.
            All metric values are macro-averaged over queries.
        """
        precisions, recalls, reciprocal_ranks = [], [], []

        for pair in self._pairs:
            query = pair["query"]
            relevant_ids = set(pair["relevant_chunk_ids"])

            try:
                results: list[RetrievedChunk] = pipeline(query, k)
            except Exception as exc:
                logger.warning("Pipeline failed for query '%s': %s", query[:60], exc)
                precisions.append(0.0)
                recalls.append(0.0)
                reciprocal_ranks.append(0.0)
                continue

            retrieved_ids = [rc.chunk.chunk_id for rc in results]
            precisions.append(self.precision_at_k(retrieved_ids, relevant_ids, k))
            recalls.append(self.recall_at_k(retrieved_ids, relevant_ids, k))
            reciprocal_ranks.append(self.mrr(retrieved_ids, relevant_ids))

        n = len(self._pairs)
        metrics = {
            f"precision@{k}": round(sum(precisions) / n, 4) if n else 0.0,
            f"recall@{k}":    round(sum(recalls) / n, 4) if n else 0.0,
            "mrr":            round(sum(reciprocal_ranks) / n, 4) if n else 0.0,
            "n_queries":      n,
        }
        logger.info("Evaluation results: %s", metrics)
        return metrics
