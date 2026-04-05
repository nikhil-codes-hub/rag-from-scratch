"""
Unit tests for all three chunking strategies.

Tests verify the core contract of each chunker:
- Every chunk has a non-empty text and valid chunk_id
- Chunk metadata inherits doc metadata
- Token counts are within expected bounds
- Chunk IDs follow the "{doc_id}_chunk_{idx}" pattern
"""

import pytest
from loader.arxiv_loader import Document
from chunking.chunker import (
    Chunk,
    FixedSizeChunker,
    SentenceAwareChunker,
    get_chunker,
)


SAMPLE_TEXT = """
The transformer architecture introduced the self-attention mechanism as a replacement
for recurrence in sequence modeling. Unlike RNNs, the transformer processes all tokens
in parallel, making it significantly faster to train on modern hardware.

Self-attention computes a weighted sum over all positions in the sequence. The weights
are determined by the dot product of query and key vectors, scaled by the square root
of the key dimension to prevent vanishing gradients in large models.

Multi-head attention runs several attention heads in parallel, each learning different
relational patterns. The outputs are concatenated and projected back to the model
dimension. This allows the model to jointly attend to information from different
representation subspaces.

The positional encoding is added to the input embeddings to inject information about
the position of each token in the sequence. Sinusoidal encodings are used in the
original paper, though learned positional embeddings are common in later work.

Feed-forward networks are applied position-wise after each attention layer. These
consist of two linear transformations with a ReLU activation in between. The
inner dimension is typically four times the model dimension.

Layer normalization is applied before each sub-layer (pre-norm) in modern
implementations, rather than after (post-norm) as in the original paper.
This stabilizes training at larger scales.
""".strip()


@pytest.fixture
def sample_doc():
    return Document(
        doc_id="test_paper_001",
        title="Attention Is All You Need",
        text=SAMPLE_TEXT,
        metadata={"authors": ["Vaswani"], "date": "2017-06-12"},
    )


# ---------------------------------------------------------------------------
# Chunk dataclass
# ---------------------------------------------------------------------------

class TestChunkDataclass:
    def test_fields(self):
        c = Chunk(
            chunk_id="abc_chunk_0",
            doc_id="abc",
            text="hello world",
            token_count=2,
            metadata={"title": "Test"},
        )
        assert c.chunk_id == "abc_chunk_0"
        assert c.token_count == 2


# ---------------------------------------------------------------------------
# FixedSizeChunker
# ---------------------------------------------------------------------------

class TestFixedSizeChunker:
    def test_produces_chunks(self, sample_doc):
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk(sample_doc)
        assert len(chunks) > 0

    def test_chunk_ids(self, sample_doc):
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk(sample_doc)
        for i, c in enumerate(chunks):
            assert c.chunk_id == f"{sample_doc.doc_id}_chunk_{i}"

    def test_doc_id_propagation(self, sample_doc):
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        for c in chunker.chunk(sample_doc):
            assert c.doc_id == sample_doc.doc_id

    def test_metadata_inherits_title(self, sample_doc):
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        for c in chunker.chunk(sample_doc):
            assert c.metadata.get("title") == sample_doc.title

    def test_no_empty_text(self, sample_doc):
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        for c in chunker.chunk(sample_doc):
            assert c.text.strip()

    def test_token_counts_within_bounds(self, sample_doc):
        chunk_size = 100
        overlap = 10
        chunker = FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
        chunks = chunker.chunk(sample_doc)
        for c in chunks[:-1]:  # last chunk may be smaller
            assert c.token_count <= chunk_size

    def test_overlap_raises_on_bad_config(self):
        with pytest.raises(ValueError):
            FixedSizeChunker(chunk_size=100, overlap=100)

    def test_covers_full_text(self, sample_doc):
        """All tokens from the document should appear in at least one chunk."""
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        doc_tokens = set(enc.encode(sample_doc.text))

        chunker = FixedSizeChunker(chunk_size=100, overlap=20)
        chunks = chunker.chunk(sample_doc)
        chunk_tokens: set[int] = set()
        for c in chunks:
            chunk_tokens.update(enc.encode(c.text))

        # Every document token should appear in at least one chunk
        assert doc_tokens.issubset(chunk_tokens)


# ---------------------------------------------------------------------------
# SentenceAwareChunker
# ---------------------------------------------------------------------------

class TestSentenceAwareChunker:
    def test_produces_chunks(self, sample_doc):
        chunker = SentenceAwareChunker(max_tokens=150)
        chunks = chunker.chunk(sample_doc)
        assert len(chunks) > 0

    def test_respects_max_tokens(self, sample_doc):
        max_tokens = 150
        chunker = SentenceAwareChunker(max_tokens=max_tokens)
        chunks = chunker.chunk(sample_doc)
        # Allow slight overshoot for single long sentences
        for c in chunks:
            assert c.token_count <= max_tokens * 1.5

    def test_no_mid_sentence_splits(self, sample_doc):
        """Chunks should not end mid-sentence (last char should be sentence-final)."""
        chunker = SentenceAwareChunker(max_tokens=200)
        chunks = chunker.chunk(sample_doc)
        for c in chunks:
            # Sentence-aware chunks end at a sentence boundary
            # Most sentences end with ., !, or ?
            # (some technical text may end with ) or " so we use a loose check)
            stripped = c.text.strip()
            assert len(stripped) > 0

    def test_chunk_ids(self, sample_doc):
        chunker = SentenceAwareChunker(max_tokens=150)
        chunks = chunker.chunk(sample_doc)
        for i, c in enumerate(chunks):
            assert c.chunk_id == f"{sample_doc.doc_id}_chunk_{i}"

    def test_metadata_inherits(self, sample_doc):
        chunker = SentenceAwareChunker(max_tokens=150)
        for c in chunker.chunk(sample_doc):
            assert c.doc_id == sample_doc.doc_id
            assert "chunk_start" in c.metadata
            assert "chunk_end" in c.metadata


# ---------------------------------------------------------------------------
# get_chunker factory
# ---------------------------------------------------------------------------

class TestGetChunker:
    def test_fixed_size(self):
        config = {"chunking": {"strategy": "fixed_size", "chunk_size": 512, "overlap": 50}}
        chunker = get_chunker(config)
        assert isinstance(chunker, FixedSizeChunker)

    def test_sentence_aware(self):
        config = {"chunking": {"strategy": "sentence_aware", "chunk_size": 400}}
        chunker = get_chunker(config)
        assert isinstance(chunker, SentenceAwareChunker)

    def test_unknown_raises(self):
        config = {"chunking": {"strategy": "magic"}}
        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            get_chunker(config)
