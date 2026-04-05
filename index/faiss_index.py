"""
FAISS index wrappers: exact flat search and approximate IVF search.

Two index types with a common interface:

FlatIndex  — IndexFlatIP (inner product on L2-normalized vectors ≡ cosine similarity).
             Exact search. O(N) per query. Use for < 10k chunks.
             No training required.

IVFIndex   — IndexIVFFlat with METRIC_L2. Divides the space into nlist Voronoi cells.
             At query time, searches only nprobe cells. Sub-linear at scale.
             Requires a training step on representative vectors before adding.
             Uses L2 distance (lower = more similar). On L2-normalized vectors,
             L2 ranking is equivalent to cosine similarity ranking.
             Use for > 10k chunks.

Design note: IndexFlatIP over IndexFlatL2 because our embeddings are L2-normalized.
On unit vectors, IP(a, b) = 1 - 0.5 * L2(a,b)^2, so the ranking is equivalent.
IP gives scores in [-1, 1] which is easier to interpret as cosine similarity.
"""

import logging
import math
from pathlib import Path
from typing import Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class FlatIndex:
    """
    Exact inner-product search over L2-normalized embeddings.

    Scores returned are cosine similarities in [-1, 1]. Higher is more similar.
    """

    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._dim: int | None = None

    # ------------------------------------------------------------------
    # Build / persist
    # ------------------------------------------------------------------

    def build(self, embeddings: np.ndarray) -> None:
        """
        Build the index from a matrix of embeddings.

        Args:
            embeddings: float32 array of shape (N, D). Must be L2-normalized.
        """
        embeddings = self._ensure_float32(embeddings)
        n, d = embeddings.shape
        self._dim = d
        self._index = faiss.IndexFlatIP(d)
        self._index.add(embeddings)
        logger.info("FlatIndex built: %d vectors, dim=%d", n, d)

    def save(self, path: str) -> None:
        """Serialize the index to disk."""
        if self._index is None:
            raise RuntimeError("Index not built — call build() first")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, path)
        logger.info("FlatIndex saved to %s", path)

    def load(self, path: str) -> None:
        """Load a previously saved index."""
        self._index = faiss.read_index(path)
        self._dim = self._index.d
        logger.info(
            "FlatIndex loaded from %s: %d vectors, dim=%d",
            path, self._index.ntotal, self._dim,
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self, query_embedding: np.ndarray, k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return top-k results for a query vector.

        Args:
            query_embedding: float32 array of shape (D,) or (1, D). L2-normalized.
            k:               number of nearest neighbors to return.

        Returns:
            Tuple of:
            - scores  (np.ndarray, shape (k,)): cosine similarities, descending.
            - indices (np.ndarray, shape (k,)): 0-based indices into the corpus.
        """
        if self._index is None:
            raise RuntimeError("Index not loaded — call build() or load() first")

        q = self._ensure_float32(query_embedding).reshape(1, -1)
        scores, indices = self._index.search(q, k)
        return scores[0], indices[0]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def ntotal(self) -> int:
        return self._index.ntotal if self._index else 0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_float32(arr: np.ndarray) -> np.ndarray:
        # FAISS requires C-contiguous float32 arrays; the division in L2
        # normalization can produce non-contiguous views.
        return np.ascontiguousarray(arr, dtype=np.float32)


class IVFIndex:
    """
    Approximate IVF search using IndexIVFFlat.

    Partitions the vector space into nlist Voronoi cells. At query time,
    only the nprobe nearest cells are searched. This gives sub-linear
    query time at the cost of recall (typically 90–99% of exact results
    with nprobe=10).

    Requires a training step with representative vectors before adding data.
    """

    def __init__(self, nlist: int | None = None, nprobe: int = 10) -> None:
        """
        Args:
            nlist:  number of Voronoi cells. If None, defaults to sqrt(N) at build time.
            nprobe: number of cells to visit at query time (default 10).
                    Higher nprobe → better recall, slower queries.
        """
        self._index: faiss.IndexIVFFlat | None = None
        self._dim: int | None = None
        self._nlist_override = nlist
        self.nprobe = nprobe

    # ------------------------------------------------------------------
    # Build / persist
    # ------------------------------------------------------------------

    def build(self, embeddings: np.ndarray) -> None:
        """
        Train and populate the IVF index.

        Training requires at least nlist * 39 vectors (FAISS heuristic).
        If the corpus is too small, falls back to nlist = N // 40.

        Args:
            embeddings: float32 array of shape (N, D). Must be L2-normalized.
        """
        embeddings = self._ensure_float32(embeddings)
        n, d = embeddings.shape
        self._dim = d

        nlist = self._nlist_override or max(1, int(math.sqrt(n)))
        # FAISS requires at least 39 training vectors per cell
        nlist = min(nlist, n // 39 or 1)
        logger.info(
            "IVFIndex: nlist=%d, nprobe=%d, N=%d, dim=%d", nlist, self.nprobe, n, d
        )

        quantizer = faiss.IndexFlatL2(d)
        self._index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)

        logger.info("Training IVF index on %d vectors...", n)
        # Limit OMP threads during training to prevent segfaults in environments
        # where a prior numpy/torch call has modified the OMP threadpool state.
        prev_threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
        self._index.train(embeddings)
        faiss.omp_set_num_threads(prev_threads)
        self._index.add(embeddings)
        self._index.nprobe = self.nprobe
        logger.info("IVFIndex built: %d vectors indexed", self._index.ntotal)

    def save(self, path: str) -> None:
        if self._index is None:
            raise RuntimeError("Index not built — call build() first")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, path)
        logger.info("IVFIndex saved to %s", path)

    def load(self, path: str) -> None:
        self._index = faiss.read_index(path)
        self._index.nprobe = self.nprobe
        self._dim = self._index.d
        logger.info(
            "IVFIndex loaded from %s: %d vectors, dim=%d, nprobe=%d",
            path, self._index.ntotal, self._dim, self.nprobe,
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self, query_embedding: np.ndarray, k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return top-k approximate nearest neighbors.

        Args:
            query_embedding: float32 array of shape (D,) or (1, D). L2-normalized.
            k:               number of results.

        Returns:
            Tuple (scores, indices) — same contract as FlatIndex.search.
        """
        if self._index is None:
            raise RuntimeError("Index not loaded — call build() or load() first")
        q = self._ensure_float32(query_embedding).reshape(1, -1)
        scores, indices = self._index.search(q, k)
        return scores[0], indices[0]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def ntotal(self) -> int:
        return self._index.ntotal if self._index else 0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_float32(arr: np.ndarray) -> np.ndarray:
        # FAISS requires C-contiguous float32 arrays; the division in L2
        # normalization can produce non-contiguous views.
        return np.ascontiguousarray(arr, dtype=np.float32)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_index(config: dict) -> "FlatIndex | IVFIndex":
    """
    Build the configured index type from a config dict.

    Args:
        config: top-level config dict (from config.yaml). Uses config['index'].

    Returns:
        Unbuilt FlatIndex or IVFIndex (call .build(embeddings) after).
    """
    idx_cfg = config.get("index", {})
    index_type = idx_cfg.get("type", "flat")

    if index_type == "flat":
        return FlatIndex()
    elif index_type == "ivf":
        return IVFIndex(nprobe=idx_cfg.get("ivf_nprobe", 10))
    else:
        raise ValueError(f"Unknown index type: '{index_type}'. Choose from: flat, ivf.")
