"""
End-to-end RAG pipeline: wires all components together.

    ingest(papers) → Load → Chunk → Embed → Index
    query(question) → Retrieve → Rerank → Generate

Usage::

    import yaml
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    pipeline = RAGPipeline(config)
    pipeline.ingest()                          # loads from arXiv per config
    answer = pipeline.query("What is attention?")
    print(answer.answer)
"""

from dotenv import load_dotenv
load_dotenv()

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from chunking.chunker import Chunk, get_chunker
from embeddings.bge_embedder import BGEEmbedder
from eval.evaluator import Evaluator
from generator.generator import GeneratedAnswer, Generator
from index.faiss_index import FlatIndex, IVFIndex, get_index
from loader.arxiv_loader import ArxivLoader, Document
from reranker.cross_encoder_reranker import CrossEncoderReranker
from retriever.retriever import RetrievedChunk, Retriever

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Production-grade RAG pipeline over arXiv ML papers.

    All components are config-driven. Swap chunker, index type, or LLM
    backend via config.yaml without touching code.
    """

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: full config dict loaded from config.yaml.
        """
        self._config = config
        self._chunks: list[Chunk] = []
        self._embeddings: Optional[np.ndarray] = None
        self._retriever: Optional[Retriever] = None

        # Instantiate components (lazy model loading happens inside each class)
        self.loader = ArxivLoader(config)
        self.chunker = get_chunker(config)
        self.embedder = BGEEmbedder(config)
        self.index = get_index(config)
        self.reranker = CrossEncoderReranker(config)
        self.generator = Generator(config)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(
        self,
        arxiv_ids: Optional[list[str]] = None,
        max_results: Optional[int] = None,
        local: bool = False,
        pdf_dir: Optional[str] = None,
    ) -> None:
        """
        Load, chunk, embed, and index documents.

        Args:
            arxiv_ids:   optional list of specific paper IDs to load.
                         If None, loads from arXiv per config categories.
            max_results: override config max_results.
            local:       if True, load PDFs from disk instead of arXiv API.
            pdf_dir:     directory containing local PDFs (default: config data_dir).
        """
        # 1. Load documents
        if local:
            docs = self.loader.load_local(pdf_dir=pdf_dir)
        elif arxiv_ids:
            docs: list[Document] = []
            for aid in arxiv_ids:
                doc = self.loader.load_single(aid)
                if doc:
                    docs.append(doc)
        else:
            docs = self.loader.load(max_results=max_results)

        logger.info("Loaded %d documents", len(docs))

        # 2. Chunk
        all_chunks: list[Chunk] = []
        for doc in docs:
            chunks = self.chunker.chunk(doc)
            all_chunks.extend(chunks)
        logger.info("Total chunks: %d", len(all_chunks))
        self._chunks = all_chunks

        # 3. Embed (cache-aware)
        cache_path = str(
            Path(self._config.get("embeddings", {}).get("cache_dir", "data/embeddings"))
            / "corpus.npy"
        )
        self._embeddings = self.embedder.load_or_compute(all_chunks, cache_path=cache_path)

        # 4. Build index
        self.index.build(self._embeddings)

        # 5. Wire up retriever
        self._retriever = Retriever(
            index=self.index,
            chunks=self._chunks,
            embedder=self.embedder,
        )
        logger.info("Pipeline ingestion complete. Ready to query.")

    def save_index(self, path: str = "data/embeddings/faiss.index") -> None:
        """Persist the FAISS index and chunks to disk for reloading without re-ingestion."""
        self.index.save(path)
        # Save chunks alongside the index so query-only runs can reload state
        chunks_path = Path(path).with_suffix(".chunks.pkl")
        with open(chunks_path, "wb") as f:
            pickle.dump(self._chunks, f)
        logger.info("Chunks saved to %s", chunks_path)

    def load_index(
        self,
        index_path: str = "data/embeddings/faiss.index",
        chunks: Optional[list[Chunk]] = None,
    ) -> None:
        """
        Load a previously saved index and rewire the retriever.

        Args:
            index_path: path to saved FAISS index file.
            chunks:     chunk list matching the index order.
                        If None, loads from .chunks.pkl or uses self._chunks.
        """
        self.index.load(index_path)
        if chunks is None and not self._chunks:
            chunks_path = Path(index_path).with_suffix(".chunks.pkl")
            if chunks_path.exists():
                with open(chunks_path, "rb") as f:
                    self._chunks = pickle.load(f)
                logger.info("Loaded %d chunks from %s", len(self._chunks), chunks_path)
            else:
                raise RuntimeError(
                    f"No chunks available. {chunks_path} not found. Run ingest() first."
                )
        chunks = chunks or self._chunks
        self._retriever = Retriever(
            index=self.index,
            chunks=chunks,
            embedder=self.embedder,
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        retriever_k: Optional[int] = None,
        reranker_top_n: Optional[int] = None,
    ) -> GeneratedAnswer:
        """
        Answer a question end-to-end: Retrieve → Rerank → Generate.

        Args:
            question:      natural language question.
            retriever_k:   override config retriever.k.
            reranker_top_n: override config reranker.top_n.

        Returns:
            GeneratedAnswer with answer text and source attribution.
        """
        if self._retriever is None:
            raise RuntimeError("Pipeline not ingested. Call ingest() first.")

        k = retriever_k or self._config.get("retriever", {}).get("k", 10)
        top_n = reranker_top_n or self._config.get("reranker", {}).get("top_n", 5)

        # 1. Retrieve
        retrieved: list[RetrievedChunk] = self._retriever.retrieve(question, k=k)
        logger.debug("Retrieved %d chunks", len(retrieved))

        # 2. Rerank
        reranked: list[RetrievedChunk] = self.reranker.rerank(question, retrieved, top_n=top_n)
        logger.debug("Reranked to top %d", len(reranked))

        # 3. Generate
        answer = self.generator.generate(question, reranked)
        return answer

    def retrieve_only(self, question: str, k: Optional[int] = None) -> list[RetrievedChunk]:
        """
        Run retrieval without reranking or generation.
        Useful for eval pass 1 (retrieval-only metrics).
        """
        if self._retriever is None:
            raise RuntimeError("Pipeline not ingested. Call ingest() first.")
        k = k or self._config.get("retriever", {}).get("k", 10)
        return self._retriever.retrieve(question, k=k)

    def retrieve_and_rerank(
        self, question: str, k: Optional[int] = None, top_n: Optional[int] = None
    ) -> list[RetrievedChunk]:
        """
        Run retrieval + reranking without generation.
        Useful for eval pass 2 (reranked metrics).
        """
        if self._retriever is None:
            raise RuntimeError("Pipeline not ingested. Call ingest() first.")
        k = k or self._config.get("retriever", {}).get("k", 10)
        top_n = top_n or self._config.get("reranker", {}).get("top_n", 5)
        retrieved = self._retriever.retrieve(question, k=k)
        return self.reranker.rerank(question, retrieved, top_n=top_n)

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def evaluate_retrieval(self, labeled_pairs_path: str, k: int = 5) -> dict:
        """Evaluate retrieval-only metrics (pre-reranking)."""
        evaluator = Evaluator(labeled_pairs_path)
        return evaluator.evaluate_pipeline(
            pipeline=self.retrieve_only,
            k=k,
        )

    def evaluate_reranked(self, labeled_pairs_path: str, k: int = 5) -> dict:
        """Evaluate reranked metrics."""
        evaluator = Evaluator(labeled_pairs_path)
        return evaluator.evaluate_pipeline(
            pipeline=self.retrieve_and_rerank,
            k=k,
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    parser = argparse.ArgumentParser(description="RAG From Scratch — query interface")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--ingest", action="store_true", help="Run ingestion first")
    parser.add_argument("--query", type=str, help="Question to answer")
    parser.add_argument(
        "--arxiv-ids", nargs="+", metavar="ID",
        help="Specific arXiv IDs to ingest (default: fetch from config categories)"
    )
    parser.add_argument(
        "--local", action="store_true",
        help="Load PDFs from data/papers/ directory instead of arXiv API (offline mode)"
    )
    parser.add_argument(
        "--pdf-dir", type=str, default=None,
        help="Directory containing local PDFs (default: config data_dir)"
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    pipeline = RAGPipeline(config)

    if args.ingest:
        pipeline.ingest(
            arxiv_ids=args.arxiv_ids,
            local=args.local,
            pdf_dir=args.pdf_dir,
        )
        pipeline.save_index()

    # Auto-load saved index if querying without --ingest
    if args.query and not args.ingest:
        index_path = "data/embeddings/faiss.index"
        if Path(index_path).exists():
            logger.info("Loading saved index from %s", index_path)
            pipeline.load_index(index_path)
        else:
            logger.error("No saved index found. Run with --ingest first.")
            return

    if args.query:
        answer = pipeline.query(args.query)
        print(f"\nAnswer:\n{answer.answer}\n")
        print("Sources:")
        for rc in answer.source_chunks:
            title = rc.chunk.metadata.get("title", rc.chunk.doc_id)
            print(f"  [{rc.rank}] {title} (score: {rc.score:.4f})")


if __name__ == "__main__":
    main()
