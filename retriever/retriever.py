"""
Semantic retriever: embeds a query and searches the FAISS index.

The retriever is intentionally thin — it owns the query→embedding→search→chunk
mapping pipeline and nothing else. Reranking is a separate concern.

Score note: FAISS IndexFlatIP returns cosine similarities in [-1, 1] for
L2-normalized vectors. Higher score = more relevant. The retriever passes
scores through as-is so callers can inspect raw similarity values.
"""

import logging
from dataclasses import dataclass

from chunking.chunker import Chunk
from embeddings.bge_embedder import BGEEmbedder
from index.faiss_index import FlatIndex, IVFIndex

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A chunk returned by the retriever, annotated with its similarity score and rank."""
    chunk: Chunk
    score: float    # cosine similarity from FAISS (higher = more relevant)
    rank: int       # 1-based rank in the result list


class Retriever:
    """
    Top-k semantic retriever backed by a FAISS index.

    Usage::

        retriever = Retriever(index=flat_index, chunks=all_chunks, embedder=embedder)
        results = retriever.retrieve("What is the transformer attention mechanism?", k=10)
    """

    def __init__(
        self,
        index: "FlatIndex | IVFIndex",
        chunks: list[Chunk],
        embedder: BGEEmbedder,
    ) -> None:
        """
        Args:
            index:   built FAISS index (FlatIndex or IVFIndex).
            chunks:  the list of Chunk objects whose embeddings are in the index,
                     in the same order as the embeddings were added.
            embedder: BGEEmbedder for query embedding.
        """
        if index.ntotal != len(chunks):
            raise ValueError(
                f"Index size ({index.ntotal}) does not match chunk list "
                f"length ({len(chunks)}). Ensure chunks and embeddings are aligned."
            )
        self._index = index
        self._chunks = chunks
        self._embedder = embedder

    def retrieve(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        """
        Embed the query and return the top-k most similar chunks.

        Args:
            query: natural language question.
            k:     number of results to return.

        Returns:
            List of RetrievedChunk, ordered by descending cosine similarity.
        """
        k = min(k, len(self._chunks))

        # 1. Embed query with BGE instruction prefix
        query_vec = self._embedder.embed_query(query)

        # 2. FAISS search → top-k scores and indices
        scores, indices = self._index.search(query_vec, k)

        # 3. Map indices → Chunk objects
        results: list[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
            if idx < 0:
                # FAISS returns -1 for unfilled slots (e.g., k > ntotal)
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=float(score),
                    rank=rank,
                )
            )

        logger.debug(
            "Retrieved %d chunks for query '%s...' (top score: %.4f)",
            len(results),
            query[:50],
            results[0].score if results else 0.0,
        )
        return results
