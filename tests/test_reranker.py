"""
Tests for CrossEncoderReranker.

Mocks the CrossEncoder model to avoid loading the actual BAAI/bge-reranker-base
weights in unit tests. The integration test (opt-in) loads the real model.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from chunking.chunker import Chunk
from reranker.cross_encoder_reranker import CrossEncoderReranker
from retriever.retriever import RetrievedChunk


def make_retrieved_chunks(n: int) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id=f"doc_chunk_{i}",
                doc_id="doc",
                text=f"Sentence {i} about transformers.",
                token_count=8,
                metadata={"title": "Test"},
            ),
            score=1.0 - i * 0.05,  # descending bi-encoder scores
            rank=i + 1,
        )
        for i in range(n)
    ]


@pytest.fixture
def config():
    return {
        "reranker": {
            "model": "BAAI/bge-reranker-base",
            "top_n": 3,
        }
    }


@pytest.fixture
def mock_reranker(config):
    with patch("reranker.cross_encoder_reranker.CrossEncoder") as MockCE:
        model = MagicMock()
        MockCE.return_value = model
        reranker = CrossEncoderReranker(config)
    return reranker, model


# ---------------------------------------------------------------------------
# Core behavior
# ---------------------------------------------------------------------------

class TestCrossEncoderReranker:
    def test_returns_top_n(self, mock_reranker):
        reranker, model = mock_reranker
        chunks = make_retrieved_chunks(10)
        # CE scores reverse the bi-encoder ranking
        model.predict.return_value = np.array([float(i) for i in range(10)])

        results = reranker.rerank("query", chunks, top_n=3)
        assert len(results) == 3

    def test_reranks_by_ce_score(self, mock_reranker):
        reranker, model = mock_reranker
        chunks = make_retrieved_chunks(5)
        # Assign highest CE score to chunk index 4 (which had the lowest bi-encoder score)
        ce_scores = [0.1, 0.2, 0.3, 0.4, 0.9]
        model.predict.return_value = np.array(ce_scores)

        results = reranker.rerank("query", chunks, top_n=3)
        # Chunk 4 should now be rank 1
        assert results[0].chunk.chunk_id == "doc_chunk_4"

    def test_ranks_are_reassigned(self, mock_reranker):
        reranker, model = mock_reranker
        chunks = make_retrieved_chunks(5)
        model.predict.return_value = np.array([0.5, 0.3, 0.8, 0.1, 0.6])

        results = reranker.rerank("query", chunks, top_n=3)
        for i, r in enumerate(results, start=1):
            assert r.rank == i

    def test_scores_descending(self, mock_reranker):
        reranker, model = mock_reranker
        chunks = make_retrieved_chunks(5)
        model.predict.return_value = np.array([0.2, 0.5, 0.1, 0.9, 0.3])

        results = reranker.rerank("query", chunks, top_n=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_empty_input_returns_empty(self, mock_reranker):
        reranker, model = mock_reranker
        results = reranker.rerank("query", [], top_n=5)
        assert results == []

    def test_top_n_defaults_from_config(self, mock_reranker):
        reranker, model = mock_reranker
        chunks = make_retrieved_chunks(10)
        model.predict.return_value = np.arange(10, dtype=float)

        results = reranker.rerank("query", chunks)  # no top_n override
        assert len(results) == 3  # config default

    def test_top_n_capped_at_input_size(self, mock_reranker):
        reranker, model = mock_reranker
        chunks = make_retrieved_chunks(2)
        model.predict.return_value = np.array([0.5, 0.8])

        results = reranker.rerank("query", chunks, top_n=10)
        assert len(results) == 2


# ---------------------------------------------------------------------------
# Integration test (opt-in)
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestIntegration:
    def test_reranks_real_query(self):
        config = {"reranker": {"model": "BAAI/bge-reranker-base", "top_n": 2}}
        reranker = CrossEncoderReranker(config)

        query = "What is the transformer self-attention mechanism?"
        chunks = [
            RetrievedChunk(
                chunk=Chunk(
                    chunk_id="c0", doc_id="d0",
                    text="Self-attention computes a weighted sum over all input positions using query, key, and value projections.",
                    token_count=18, metadata={"title": "Attention Is All You Need"},
                ),
                score=0.9, rank=1,
            ),
            RetrievedChunk(
                chunk=Chunk(
                    chunk_id="c1", doc_id="d0",
                    text="The stock market saw significant gains on Wednesday despite inflation concerns.",
                    token_count=14, metadata={"title": "Financial News"},
                ),
                score=0.8, rank=2,
            ),
        ]

        results = reranker.rerank(query, chunks, top_n=2)
        # The attention-related chunk should be ranked higher
        assert results[0].chunk.chunk_id == "c0"
