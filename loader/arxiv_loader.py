"""
arXiv document loader.

Downloads papers via the arXiv API, parses PDFs with pdfplumber, and returns
Document objects. No external RAG framework dependencies.

Design decisions:
- pdfplumber over PyMuPDF: better multi-column layout handling for arXiv papers.
- References stripped by heuristic section header match — not perfect but good enough
  for ML papers that always end with "References".
- Equations are left as-is (text artifacts like "W = QK^T / sqrt(d_k)"). Skipping
  them entirely loses context; better to have noisy math than missing it.
"""

import io
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import arxiv
import pdfplumber
import requests

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A single parsed arXiv paper."""
    doc_id: str          # arxiv_id, e.g. "1706.03762"
    title: str
    text: str            # full extracted body text
    metadata: dict = field(default_factory=dict)
    # metadata keys: authors, date, category, url, abstract


class ArxivLoader:
    """
    Downloads arXiv papers by category and extracts full text from their PDFs.

    Usage::

        loader = ArxivLoader(config)
        documents = loader.load(max_results=100)
    """

    # Section headers that mark the start of the references block.
    _REF_HEADERS = re.compile(
        r"^\s*(References|Bibliography|Works Cited)\s*$",
        re.IGNORECASE | re.MULTILINE,
    )

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: top-level config dict (loaded from config.yaml).
                    Uses config['arxiv'] sub-section.
        """
        arxiv_cfg = config.get("arxiv", {})
        self.categories: list[str] = arxiv_cfg.get("categories", ["cs.AI"])
        self.max_results: int = arxiv_cfg.get("max_results", 100)
        self.data_dir = Path(arxiv_cfg.get("data_dir", "data/papers"))
        self.data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, max_results: Optional[int] = None) -> list["Document"]:
        """
        Fetch papers from arXiv and return parsed Document objects.

        Iterates over configured categories, downloads each PDF, parses it,
        and deduplicates by arxiv_id.

        Args:
            max_results: override the config value — useful for quick tests.

        Returns:
            List of Document objects (deduped).
        """
        target = max_results or self.max_results
        results_per_category = max(1, target // len(self.categories))

        seen_ids: set[str] = set()
        documents: list[Document] = []

        for category in self.categories:
            logger.info("Fetching %d papers from %s", results_per_category, category)
            papers = self._search_category(category, results_per_category)

            for paper in papers:
                arxiv_id = paper.get_short_id()
                if arxiv_id in seen_ids:
                    continue
                seen_ids.add(arxiv_id)

                doc = self._process_paper(paper)
                if doc is not None:
                    documents.append(doc)
                    logger.info(
                        "[%d/%d] Loaded: %s", len(documents), target, arxiv_id
                    )

                if len(documents) >= target:
                    break

            if len(documents) >= target:
                break

        logger.info("Loaded %d documents total", len(documents))
        return documents

    def load_single(self, arxiv_id: str) -> Optional["Document"]:
        """
        Load a single paper by its arXiv ID.

        Args:
            arxiv_id: e.g. "1706.03762" or "2301.00001v2"

        Returns:
            Document or None if download/parse fails.
        """
        client = arxiv.Client()
        search = arxiv.Search(id_list=[arxiv_id])
        results = list(client.results(search))
        if not results:
            logger.warning("No result found for arxiv_id=%s", arxiv_id)
            return None
        return self._process_paper(results[0])

    def load_local(self, pdf_dir: Optional[str] = None) -> list["Document"]:
        """
        Load papers from local PDF files — no network required.

        PDF filenames are used as doc_id (minus .pdf extension).
        Place PDFs in data/papers/ (or the configured data_dir).

        Args:
            pdf_dir: optional override for the directory to scan.

        Returns:
            List of Document objects parsed from local PDFs.
        """
        scan_dir = Path(pdf_dir) if pdf_dir else self.data_dir
        if not scan_dir.exists():
            logger.warning("PDF directory does not exist: %s", scan_dir)
            return []

        pdf_files = sorted(scan_dir.glob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files found in %s", scan_dir)
            return []

        documents: list[Document] = []
        for pdf_path in pdf_files:
            doc_id = pdf_path.stem  # filename without .pdf
            try:
                text = self._parse_pdf(pdf_path)
            except Exception as exc:
                logger.warning("PDF parse failed for %s: %s", pdf_path.name, exc)
                continue

            if not text.strip():
                logger.warning("Empty text extracted for %s — skipping", pdf_path.name)
                continue

            documents.append(Document(
                doc_id=doc_id,
                title=doc_id,  # no metadata available from local files
                text=text,
                metadata={"source": str(pdf_path)},
            ))
            logger.info("[%d] Loaded local PDF: %s", len(documents), pdf_path.name)

        logger.info("Loaded %d documents from local PDFs", len(documents))
        return documents

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _search_category(self, category: str, max_results: int) -> list:
        """Return arxiv.Result objects for a given category."""
        client = arxiv.Client(
            page_size=min(max_results, 100),
            delay_seconds=3,
            num_retries=3,
        )
        search = arxiv.Search(
            query=f"cat:{category}",
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
        return list(client.results(search))

    def _process_paper(self, paper) -> Optional["Document"]:
        """Download PDF, parse it, and return a Document."""
        arxiv_id = paper.get_short_id()
        pdf_path = self.data_dir / f"{arxiv_id}.pdf"

        # Download only if not cached
        if not pdf_path.exists():
            try:
                self._download_pdf(paper.pdf_url, pdf_path)
            except Exception as exc:
                logger.warning("PDF download failed for %s: %s", arxiv_id, exc)
                return None

        # Parse PDF
        try:
            text = self._parse_pdf(pdf_path)
        except Exception as exc:
            logger.warning("PDF parse failed for %s: %s", arxiv_id, exc)
            return None

        if not text.strip():
            logger.warning("Empty text extracted for %s — skipping", arxiv_id)
            return None

        return Document(
            doc_id=arxiv_id,
            title=paper.title,
            text=text,
            metadata={
                "authors": [a.name for a in paper.authors],
                "date": paper.published.isoformat() if paper.published else None,
                "category": [str(t) for t in paper.categories],
                "url": paper.entry_id,
                "abstract": paper.summary,
            },
        )

    def _download_pdf(self, url: str, dest: Path) -> None:
        """Download a PDF with retry logic and polite rate-limiting."""
        logger.debug("Downloading %s → %s", url, dest)
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=60)
                response.raise_for_status()
                dest.write_bytes(response.content)
                time.sleep(1)  # polite pause — arXiv rate limits at ~3 req/s
                return
            except requests.RequestException as exc:
                if attempt == 2:
                    raise
                wait = 2 ** attempt
                logger.debug("Retry %d for %s after %ds: %s", attempt + 1, url, wait, exc)
                time.sleep(wait)

    def _parse_pdf(self, pdf_path: Path) -> str:
        """
        Extract body text from a PDF using pdfplumber.

        Strategy:
        1. Extract text page-by-page.
        2. Concatenate with double newlines (preserves paragraph separation).
        3. Strip the references section (everything after the first "References" header).
        4. Normalize whitespace artifacts from multi-column layouts.
        """
        pages: list[str] = []

        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text(x_tolerance=3, y_tolerance=3)
                if page_text:
                    pages.append(page_text)

        full_text = "\n\n".join(pages)
        full_text = self._strip_references(full_text)
        full_text = self._normalize_whitespace(full_text)
        return full_text

    def _strip_references(self, text: str) -> str:
        """Remove the references section and everything after it."""
        match = self._REF_HEADERS.search(text)
        if match:
            return text[: match.start()].strip()
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """
        Clean up common PDF extraction artifacts.

        - Collapse 3+ consecutive newlines to 2 (paragraph break).
        - Remove hyphenation at line breaks (e.g. "trans-\\nformer" → "transformer").
        - Collapse multiple spaces.
        """
        # Dehyphenate line breaks: "some-\nword" → "someword"
        text = re.sub(r"-\n(\w)", r"\1", text)
        # Collapse 3+ newlines → paragraph break
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Collapse multiple spaces (not newlines)
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.strip()
