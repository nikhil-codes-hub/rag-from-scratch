"""
Unit and integration tests for BGEEmbedder.

Unit tests mock the SentenceTransformer to avoid loading the model in CI.
Integration tests (opt-in, marked @pytest.mark.integration) actually load
BAAI/bge-base-en-v1.5 and verify embedding quality.
"""

import hashlib
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from chunking.chunker import Chunk
from embeddings.bge_embedder import BGE_QUERY_PREFIX, BGEEmbedder


@pytest.fixture
def config(tmp_path):
    return {
        "embeddings": {
            "model": "BAAI/bge-base-en-v1.5",
            "batch_size": 32,
            "cache_dir": str(tmp_path / "embeddings"),
            "normalize": True,
        }
    }


def make_chunks(n: int = 5) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"doc_chunk_{i}",
            doc_id="doc",
            text=f"Sample text sentence number {i} about machine learning.",
            token_count=10,
        )
        for i in range(n)
    ]


def mock_embedder(config):
    """Return a BGEEmbedder with SentenceTransformer mocked out."""
    with patch("embeddings.bge_embedder.SentenceTransformer") as MockST:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(
            side_effect=lambda texts, **kwargs: np.random.randn(len(texts), 768).astype(np.float32)
        )
        # BGEEmbedder calls model.to(device) — make .to() return the same mock
        mock_model.to = MagicMock(return_value=mock_model)
        MockST.return_value = mock_model
        embedder = BGEEmbedder(config)
    return embedder


# ---------------------------------------------------------------------------
# Output shape and type
# ---------------------------------------------------------------------------

class TestEmbedDocuments:
    def test_output_shape(self, config):
        embedder = mock_embedder(config)
        chunks = make_chunks(10)
        embeddings = embedder.embed_documents(chunks)
        assert embeddings.shape == (10, 768)

    def test_output_dtype(self, config):
        embedder = mock_embedder(config)
        embeddings = embedder.embed_documents(make_chunks(5))
        assert embeddings.dtype == np.float32

    def test_single_chunk(self, config):
        embedder = mock_embedder(config)
        embeddings = embedder.embed_documents(make_chunks(1))
        assert embeddings.shape == (1, 768)


class TestEmbedQuery:
    def test_output_shape(self, config):
        embedder = mock_embedder(config)
        vec = embedder.embed_query("What is attention?")
        assert vec.shape == (768,)

    def test_prefix_applied(self, config):
        """Verify the BGE query prefix is prepended when embedding queries."""
        with patch("embeddings.bge_embedder.SentenceTransformer") as MockST:
            mock_model = MagicMock()
            captured = {}

            def capture_encode(texts, **kwargs):
                captured["texts"] = texts
                return np.random.randn(len(texts), 768).astype(np.float32)

            mock_model.encode = MagicMock(side_effect=capture_encode)
            mock_model.to = MagicMock(return_value=mock_model)
            MockST.return_value = mock_model
            embedder = BGEEmbedder(config)

        embedder.embed_query("transformer architecture")
        assert captured["texts"][0].startswith(BGE_QUERY_PREFIX)

    def test_no_prefix_for_documents(self, config):
        """Documents should NOT get the query prefix."""
        with patch("embeddings.bge_embedder.SentenceTransformer") as MockST:
            mock_model = MagicMock()
            captured = {}

            def capture_encode(texts, **kwargs):
                captured["texts"] = texts
                return np.random.randn(len(texts), 768).astype(np.float32)

            mock_model.encode = MagicMock(side_effect=capture_encode)
            mock_model.to = MagicMock(return_value=mock_model)
            MockST.return_value = mock_model
            embedder = BGEEmbedder(config)

        chunks = make_chunks(2)
        embedder.embed_documents(chunks)
        for t in captured["texts"]:
            assert not t.startswith(BGE_QUERY_PREFIX)


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

class TestLoadOrCompute:
    def test_saves_to_disk(self, config, tmp_path):
        embedder = mock_embedder(config)
        chunks = make_chunks(3)
        cache_path = str(tmp_path / "test.npy")
        embedder.load_or_compute(chunks, cache_path=cache_path)
        assert Path(cache_path).exists()
        assert Path(cache_path).with_suffix(".sha256").exists()

    def test_cache_hit_skips_recompute(self, config, tmp_path):
        with patch("embeddings.bge_embedder.SentenceTransformer") as MockST:
            mock_model = MagicMock()
            call_count = {"n": 0}

            def counting_encode(texts, **kwargs):
                call_count["n"] += 1
                return np.random.randn(len(texts), 768).astype(np.float32)

            mock_model.encode = MagicMock(side_effect=counting_encode)
            mock_model.to = MagicMock(return_value=mock_model)
            MockST.return_value = mock_model
            embedder = BGEEmbedder(config)

        chunks = make_chunks(3)
        cache_path = str(tmp_path / "corpus.npy")

        # First call — computes
        embedder.load_or_compute(chunks, cache_path=cache_path)
        calls_after_first = call_count["n"]

        # Second call — should hit cache
        embedder.load_or_compute(chunks, cache_path=cache_path)
        assert call_count["n"] == calls_after_first, "Cache miss: encode called again"

    def test_cache_invalidated_on_corpus_change(self, config, tmp_path):
        with patch("embeddings.bge_embedder.SentenceTransformer") as MockST:
            mock_model = MagicMock()
            call_count = {"n": 0}

            def counting_encode(texts, **kwargs):
                call_count["n"] += 1
                return np.random.randn(len(texts), 768).astype(np.float32)

            mock_model.encode = MagicMock(side_effect=counting_encode)
            mock_model.to = MagicMock(return_value=mock_model)
            MockST.return_value = mock_model
            embedder = BGEEmbedder(config)

        cache_path = str(tmp_path / "corpus.npy")
        chunks_v1 = make_chunks(3)
        embedder.load_or_compute(chunks_v1, cache_path=cache_path)
        calls_v1 = call_count["n"]

        # Change the corpus — cache should be invalidated
        chunks_v2 = make_chunks(4)
        chunks_v2[0] = Chunk(
            chunk_id="doc_chunk_0",
            doc_id="doc",
            text="Completely different text.",
            token_count=5,
        )
        embedder.load_or_compute(chunks_v2, cache_path=cache_path)
        assert call_count["n"] > calls_v1


# ---------------------------------------------------------------------------
# Hash helper
# ---------------------------------------------------------------------------

class TestHashChunks:
    def test_same_chunks_same_hash(self):
        chunks = make_chunks(5)
        h1 = BGEEmbedder._hash_chunks(chunks)
        h2 = BGEEmbedder._hash_chunks(chunks)
        assert h1 == h2

    def test_different_chunks_different_hash(self):
        chunks_a = make_chunks(5)
        chunks_b = make_chunks(5)
        chunks_b[0] = Chunk(
            chunk_id="doc_chunk_0", doc_id="doc",
            text="Completely different.", token_count=3,
        )
        assert BGEEmbedder._hash_chunks(chunks_a) != BGEEmbedder._hash_chunks(chunks_b)


# ---------------------------------------------------------------------------
# Integration test (opt-in)
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestIntegration:
    def test_embedding_quality(self, config, tmp_path):
        """Cosine similarity between a query and its relevant passage should be > 0.7."""
        config["embeddings"]["cache_dir"] = str(tmp_path)
        embedder = BGEEmbedder(config)

        query = "What is the transformer attention mechanism?"
        relevant = Chunk(
            chunk_id="c0", doc_id="d0",
            text="The transformer uses scaled dot-product attention to relate different positions.",
            token_count=15,
        )
        irrelevant = Chunk(
            chunk_id="c1", doc_id="d0",
            text="The stock market closed higher on Friday.",
            token_count=10,
        )

        doc_embs = embedder.embed_documents([relevant, irrelevant])
        q_emb = embedder.embed_query(query)

        sim_relevant = float(np.dot(q_emb, doc_embs[0]))
        sim_irrelevant = float(np.dot(q_emb, doc_embs[1]))

        assert sim_relevant > 0.7, f"Expected sim > 0.7, got {sim_relevant:.4f}"
        assert sim_relevant > sim_irrelevant, "Irrelevant chunk scored higher than relevant"
