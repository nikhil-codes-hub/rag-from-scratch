"""
Cross-encoder reranker using BAAI/bge-reranker-base.

Why a cross-encoder after bi-encoder retrieval?

The bi-encoder (BGE) embeds query and document independently and compares via
dot product. This is fast but misses fine-grained query-document interaction.
A cross-encoder takes the (query, document) pair as a single input and outputs
a relevance scalar. It attends jointly to both sides — much more accurate, but
O(N) inference cost means you can't run it over the full corpus.

The standard two-stage pipeline:
  1. Bi-encoder retrieves top-k (e.g., k=50) cheaply.
  2. Cross-encoder rescores top-k and returns top-n (e.g., n=5) accurately.

Expected recall gain: 5–15% over retrieval-only at Recall@5.
"""

import logging
from dataclasses import dataclass

from sentence_transformers import CrossEncoder

from retriever.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Reranks retrieved chunks using a cross-encoder relevance model.

    Usage::

        reranker = CrossEncoderReranker(config)
        reranked = reranker.rerank(query, retrieved_chunks, top_n=5)
    """

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: top-level config dict. Uses config['reranker'] sub-section.
        """
        reranker_cfg = config.get("reranker", {})
        self.model_name: str = reranker_cfg.get("model", "BAAI/bge-reranker-base")
        self.top_n: int = reranker_cfg.get("top_n", 5)

        logger.info("Loading cross-encoder: %s", self.model_name)
        self._model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        Score all (query, chunk) pairs and return top_n by cross-encoder score.

        The cross-encoder score replaces the bi-encoder cosine similarity.
        Ranks are reassigned starting from 1.

        Args:
            query:   natural language question.
            chunks:  list of RetrievedChunk from the retriever.
            top_n:   number of results to return (default: self.top_n from config).

        Returns:
            List of RetrievedChunk, top_n long, ordered by cross-encoder score desc.
        """
        if not chunks:
            return []

        n = top_n or self.top_n
        n = min(n, len(chunks))

        # Build (query, passage) pairs
        pairs = [(query, rc.chunk.text) for rc in chunks]

        # Cross-encoder inference — batched automatically by sentence-transformers
        ce_scores = self._model.predict(pairs, show_progress_bar=False)

        # Sort by cross-encoder score descending
        scored = sorted(
            zip(ce_scores, chunks),
            key=lambda x: x[0],
            reverse=True,
        )

        # Rebuild RetrievedChunk list with updated scores and ranks
        reranked: list[RetrievedChunk] = []
        for rank, (score, rc) in enumerate(scored[:n], start=1):
            reranked.append(
                RetrievedChunk(
                    chunk=rc.chunk,
                    score=float(score),
                    rank=rank,
                )
            )

        logger.debug(
            "Reranked %d → %d chunks. Top CE score: %.4f",
            len(chunks),
            len(reranked),
            reranked[0].score if reranked else 0.0,
        )
        return reranked
