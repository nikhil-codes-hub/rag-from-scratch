"""
Three chunking strategies for RAG document preparation.

All chunkers share BaseChunker interface: chunk(document) → List[Chunk].

Strategy summary:
- FixedSizeChunker:      512 tokens, 50-token overlap. Token-aware but sentence-blind.
                         Fastest. Lowest coherence near chunk boundaries.
- SentenceAwareChunker:  Sentence-boundary splits, max 400 tokens per chunk.
                         Good balance of speed and coherence.
- SemanticChunker:       Embeds each sentence with BGE, merges adjacent sentences
                         above cosine similarity threshold. Best semantic coherence.
                         Expensive — calls a GPU/CPU model per sentence.

Design note: tiktoken is used for all token counting (not word count or character count)
because FAISS retrieval and LLM context windows are both token-bounded. Using char/word
counts here would cause silent mismatches downstream.
"""

import logging
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import tiktoken

from loader.arxiv_loader import Document

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A single chunk derived from a Document."""
    chunk_id: str        # f"{doc_id}_chunk_{idx}"
    doc_id: str
    text: str
    token_count: int
    metadata: dict = field(default_factory=dict)
    # metadata inherits from parent Document and adds: chunk_start, chunk_end (token offsets)


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------

class BaseChunker(ABC):
    """Abstract base for all chunking strategies."""

    def chunk(self, document: Document) -> list[Chunk]:
        """
        Split a Document into a list of Chunks.

        Args:
            document: parsed Document from ArxivLoader.

        Returns:
            List of Chunk objects, ordered as they appear in the source text.
        """
        raise NotImplementedError

    def _make_chunk(
        self,
        doc: Document,
        text: str,
        idx: int,
        token_start: int,
        token_end: int,
    ) -> Chunk:
        """Factory helper — builds a Chunk with inherited metadata."""
        metadata = dict(doc.metadata)
        metadata["chunk_start"] = token_start
        metadata["chunk_end"] = token_end
        metadata["title"] = doc.title
        return Chunk(
            chunk_id=f"{doc.doc_id}_chunk_{idx}",
            doc_id=doc.doc_id,
            text=text.strip(),
            token_count=token_end - token_start,
            metadata=metadata,
        )


# ---------------------------------------------------------------------------
# FixedSizeChunker
# ---------------------------------------------------------------------------

class FixedSizeChunker(BaseChunker):
    """
    Splits document text into fixed-size windows of `chunk_size` tokens
    with `overlap` token overlap between consecutive chunks.

    Fast and simple. The overlap preserves context that would otherwise be
    cut at the boundary — at the cost of some redundancy in the index.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        """
        Args:
            chunk_size: number of tokens per chunk (default 512).
            overlap:    number of tokens to repeat at the start of each
                        subsequent chunk (default 50).
        """
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._enc = tiktoken.get_encoding("cl100k_base")

    def chunk(self, document: Document) -> list[Chunk]:
        tokens = self._enc.encode(document.text)
        chunks: list[Chunk] = []
        step = self.chunk_size - self.overlap
        idx = 0

        for start in range(0, len(tokens), step):
            end = min(start + self.chunk_size, len(tokens))
            window_tokens = tokens[start:end]
            text = self._enc.decode(window_tokens)
            chunks.append(self._make_chunk(document, text, idx, start, end))
            idx += 1
            if end == len(tokens):
                break

        logger.debug(
            "FixedSize: %d chunks from doc '%s'", len(chunks), document.doc_id
        )
        return chunks


# ---------------------------------------------------------------------------
# SentenceAwareChunker
# ---------------------------------------------------------------------------

class SentenceAwareChunker(BaseChunker):
    """
    Splits on sentence boundaries using NLTK sent_tokenize, then greedily
    packs sentences into chunks up to `max_tokens`. When a chunk is full,
    the next chunk begins at a sentence boundary (no mid-sentence splits).

    Overlap is at the sentence level: the last `overlap_sentences` sentences
    of each chunk are prepended to the next chunk.
    """

    def __init__(
        self,
        max_tokens: int = 400,
        overlap_sentences: int = 1,
    ) -> None:
        """
        Args:
            max_tokens:        token cap per chunk (default 400).
            overlap_sentences: number of sentences to repeat at the start of
                               the next chunk for context continuity (default 1).
        """
        import nltk
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)

        self.max_tokens = max_tokens
        self.overlap_sentences = overlap_sentences
        self._enc = tiktoken.get_encoding("cl100k_base")
        self._sent_tokenize = nltk.sent_tokenize

    def chunk(self, document: Document) -> list[Chunk]:
        sentences = self._sent_tokenize(document.text)
        sentence_tokens = [self._enc.encode(s) for s in sentences]

        chunks: list[Chunk] = []
        chunk_idx = 0
        i = 0
        token_offset = 0  # running token count into the document

        while i < len(sentences):
            current_sents: list[str] = []
            current_tokens: list[list[int]] = []
            running_count = 0

            while i < len(sentences):
                s_tokens = sentence_tokens[i]
                if running_count + len(s_tokens) > self.max_tokens and current_sents:
                    break
                current_sents.append(sentences[i])
                current_tokens.append(s_tokens)
                running_count += len(s_tokens)
                i += 1

            if not current_sents:
                # Single sentence exceeds max_tokens — include it anyway to avoid
                # infinite loop; it'll be a slightly oversized chunk.
                current_sents.append(sentences[i])
                current_tokens.append(sentence_tokens[i])
                running_count = len(sentence_tokens[i])
                i += 1

            chunk_text = " ".join(current_sents)
            chunk_end = token_offset + running_count
            chunks.append(
                self._make_chunk(document, chunk_text, chunk_idx, token_offset, chunk_end)
            )
            chunk_idx += 1

            # Overlap: step back overlap_sentences before the end of this chunk
            overlap_count = min(self.overlap_sentences, len(current_sents) - 1)
            if overlap_count > 0:
                i -= overlap_count
                token_offset = chunk_end - sum(
                    len(t) for t in current_tokens[-overlap_count:]
                )
            else:
                token_offset = chunk_end

        logger.debug(
            "SentenceAware: %d chunks from doc '%s'", len(chunks), document.doc_id
        )
        return chunks


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------

class SemanticChunker(BaseChunker):
    """
    Embeds individual sentences using BGE and merges adjacent sentences whose
    cosine similarity exceeds `threshold`. Produces semantically coherent
    chunks of 3–6 sentences.

    This is the most expensive strategy. It runs BGE inference once per
    document at chunk time. The resulting chunks have tighter topical focus,
    which tends to improve retrieval precision.

    The merge algorithm is greedy left-to-right: start a new chunk when
    the similarity between the running chunk centroid and the next sentence
    drops below threshold, or when max_sentences is reached.
    """

    def __init__(
        self,
        threshold: float = 0.75,
        min_sentences: int = 2,
        max_sentences: int = 8,
        embedding_model: str = "BAAI/bge-base-en-v1.5",
    ) -> None:
        """
        Args:
            threshold:        cosine similarity threshold to keep merging (default 0.75).
            min_sentences:    minimum sentences per chunk (default 2).
            max_sentences:    maximum sentences per chunk — hard cap (default 8).
            embedding_model:  BGE model for sentence embedding.
        """
        from sentence_transformers import SentenceTransformer
        import nltk
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)

        self.threshold = threshold
        self.min_sentences = min_sentences
        self.max_sentences = max_sentences
        self._model = SentenceTransformer(embedding_model)
        self._enc = tiktoken.get_encoding("cl100k_base")
        self._sent_tokenize = nltk.sent_tokenize

    def chunk(self, document: Document) -> list[Chunk]:
        sentences = self._sent_tokenize(document.text)
        if not sentences:
            return []

        # Embed all sentences in one batch (much faster than one-by-one)
        embeddings = self._model.encode(
            sentences, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )  # shape: (N, D)

        groups = self._group_sentences(sentences, embeddings)

        chunks: list[Chunk] = []
        token_offset = 0
        for idx, group in enumerate(groups):
            text = " ".join(group)
            token_count = len(self._enc.encode(text))
            chunks.append(
                self._make_chunk(document, text, idx, token_offset, token_offset + token_count)
            )
            token_offset += token_count

        logger.debug(
            "Semantic: %d chunks from doc '%s'", len(chunks), document.doc_id
        )
        return chunks

    def _group_sentences(
        self, sentences: list[str], embeddings: np.ndarray
    ) -> list[list[str]]:
        """
        Greedy merge: group sentences whose embeddings are similar.

        Uses the running mean embedding of the current group as the centroid.
        When similarity between centroid and next sentence drops below threshold,
        or max_sentences is reached, start a new group.
        """
        groups: list[list[str]] = []
        current_group: list[str] = [sentences[0]]
        current_embs: list[np.ndarray] = [embeddings[0]]

        for i in range(1, len(sentences)):
            centroid = np.mean(current_embs, axis=0)
            centroid /= np.linalg.norm(centroid) + 1e-10
            sim = float(np.dot(centroid, embeddings[i]))

            if (
                sim >= self.threshold
                and len(current_group) < self.max_sentences
            ):
                current_group.append(sentences[i])
                current_embs.append(embeddings[i])
            else:
                groups.append(current_group)
                current_group = [sentences[i]]
                current_embs = [embeddings[i]]

        if current_group:
            groups.append(current_group)

        # Merge very short groups into the previous group to hit min_sentences
        return self._enforce_min_size(groups)

    def _enforce_min_size(self, groups: list[list[str]]) -> list[list[str]]:
        """Merge groups below min_sentences into the previous group."""
        if not groups:
            return groups
        merged: list[list[str]] = [groups[0]]
        for g in groups[1:]:
            if len(g) < self.min_sentences:
                merged[-1].extend(g)
            else:
                merged.append(g)
        return merged


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_chunker(config: dict) -> BaseChunker:
    """
    Build the configured chunker from a config dict.

    Args:
        config: top-level config dict (from config.yaml).
                Uses config['chunking'] sub-section.

    Returns:
        Instantiated chunker.

    Raises:
        ValueError: if strategy is unknown.
    """
    chunking_cfg = config.get("chunking", {})
    strategy = chunking_cfg.get("strategy", "sentence_aware")

    if strategy == "fixed_size":
        return FixedSizeChunker(
            chunk_size=chunking_cfg.get("chunk_size", 512),
            overlap=chunking_cfg.get("overlap", 50),
        )
    elif strategy == "sentence_aware":
        return SentenceAwareChunker(
            max_tokens=chunking_cfg.get("chunk_size", 400),
        )
    elif strategy == "semantic":
        return SemanticChunker(
            threshold=chunking_cfg.get("semantic_threshold", 0.75),
            embedding_model=config.get("embeddings", {}).get(
                "model", "BAAI/bge-base-en-v1.5"
            ),
        )
    else:
        raise ValueError(f"Unknown chunking strategy: '{strategy}'. "
                         f"Choose from: fixed_size, sentence_aware, semantic.")
