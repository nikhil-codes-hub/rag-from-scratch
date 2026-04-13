"""
BGE embedding wrapper with batch processing, L2 normalization, and disk caching.

Model: BAAI/bge-base-en-v1.5 (768-dimensional embeddings).

Key design decisions:
- L2 normalization is non-negotiable for cosine similarity via FAISS IndexFlatIP
  (or equivalently, using IndexFlatL2 on normalized vectors). Without it, distance
  magnitude conflates with direction.
- BGE requires an instruction prefix on queries (NOT on documents). This is a
  BGE-specific quirk — the model was fine-tuned with this asymmetry.
- Disk caching (numpy .npy) prevents re-embedding on every run. The cache key is
  the SHA256 hash of all chunk texts so stale caches are never silently reused
  when the corpus changes.
- Batch size 32 is a safe default for CPU. On GPU with A100 you could push to 512.
"""

import hashlib
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from chunking.chunker import Chunk

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BGEEmbedder:
    """
    Wraps BAAI/bge-base-en-v1.5 for batch document and query embedding.

    Usage::

        embedder = BGEEmbedder(config)
        embeddings = embedder.load_or_compute(chunks, cache_path="data/embeddings/corpus.npy")
        query_vec  = embedder.embed_query("What is the transformer attention mechanism?")
    """

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: top-level config dict. Uses config['embeddings'] sub-section.
        """
        emb_cfg = config.get("embeddings", {})
        self.model_name: str = emb_cfg.get("model", "BAAI/bge-base-en-v1.5")
        self.batch_size: int = emb_cfg.get("batch_size", 32)
        self.normalize: bool = emb_cfg.get("normalize", True)
        self.cache_dir = Path(emb_cfg.get("cache_dir", "data/embeddings"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Loading embedding model: %s", self.model_name)
        self._model = SentenceTransformer(self.model_name)

        # Use GPU if available; inference only (no gradient)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = self._model.to(device)
        logger.info("Embedding model on device: %s", device)

        # BGE query prefix is only needed for BGE models
        self._use_query_prefix = "bge" in self.model_name.lower()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_documents(self, chunks: list[Chunk]) -> np.ndarray:
        """
        Embed a list of Chunk objects in batches.

        Documents are embedded WITHOUT the instruction prefix — this is the BGE
        asymmetry: only queries get the prefix.

        Args:
            chunks: list of Chunk objects.

        Returns:
            np.ndarray of shape (N, 768), float32, L2-normalized if self.normalize.
        """
        texts = [c.text for c in chunks]
        return self._embed_texts(texts, add_prefix=False)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string with the BGE instruction prefix.

        Args:
            query: natural language query.

        Returns:
            np.ndarray of shape (768,), float32, L2-normalized.
        """
        result = self._embed_texts([query], add_prefix=self._use_query_prefix)
        return result[0]

    def load_or_compute(
        self,
        chunks: list[Chunk],
        cache_path: Optional[str] = None,
    ) -> np.ndarray:
        """
        Return embeddings for chunks, loading from cache if valid or computing fresh.

        Cache validity is checked by comparing the SHA256 hash of all chunk texts
        stored alongside the .npy file. If the corpus changes, the cache is
        automatically invalidated.

        Args:
            chunks:     list of Chunk objects to embed.
            cache_path: path to .npy file (default: cache_dir/corpus.npy).

        Returns:
            np.ndarray of shape (N, 768).
        """
        npy_path = Path(cache_path) if cache_path else self.cache_dir / "corpus.npy"
        hash_path = npy_path.with_suffix(".sha256")

        corpus_hash = self._hash_chunks(chunks)

        if npy_path.exists() and hash_path.exists():
            cached_hash = hash_path.read_text().strip()
            if cached_hash == corpus_hash:
                logger.info("Cache hit — loading embeddings from %s", npy_path)
                return np.load(str(npy_path))
            else:
                logger.info("Cache invalidated (corpus changed) — recomputing")

        logger.info("Computing embeddings for %d chunks", len(chunks))
        embeddings = self.embed_documents(chunks)
        np.save(str(npy_path), embeddings)
        hash_path.write_text(corpus_hash)
        logger.info("Embeddings saved to %s", npy_path)
        return embeddings

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _embed_texts(self, texts: list[str], add_prefix: bool) -> np.ndarray:
        """
        Core embedding loop with batching.

        Args:
            texts:      list of strings to embed.
            add_prefix: whether to prepend BGE_QUERY_PREFIX.

        Returns:
            np.ndarray of shape (N, 768).
        """
        if add_prefix:
            texts = [BGE_QUERY_PREFIX + t for t in texts]

        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    @staticmethod
    def _hash_chunks(chunks: list[Chunk]) -> str:
        """Compute a SHA256 hash over all chunk texts (order-sensitive)."""
        h = hashlib.sha256()
        for c in chunks:
            h.update(c.text.encode("utf-8"))
        return h.hexdigest()
