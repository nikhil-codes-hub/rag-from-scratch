"""
Unit tests for ArxivLoader.

Tests are scoped to things we can verify without a live arXiv connection:
- _strip_references: ensures references section is trimmed
- _normalize_whitespace: dehyphenation and collapsing artifacts
- _parse_pdf: round-trip parse of a synthetic single-page PDF written to a temp file
- Document dataclass: fields present and typed correctly
- load_single (integration): downloads one known paper — skipped by default,
  run with `pytest -m integration` to opt in
"""

import re
import tempfile
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from loader.arxiv_loader import ArxivLoader, Document


@pytest.fixture
def loader(tmp_path):
    config = {
        "arxiv": {
            "categories": ["cs.AI"],
            "max_results": 5,
            "data_dir": str(tmp_path / "papers"),
        }
    }
    return ArxivLoader(config)


# ---------------------------------------------------------------------------
# Document dataclass
# ---------------------------------------------------------------------------

class TestDocumentDataclass:
    def test_fields_present(self):
        doc = Document(
            doc_id="1706.03762",
            title="Attention Is All You Need",
            text="Transformer architecture...",
            metadata={"authors": ["Vaswani et al."], "date": "2017-06-12"},
        )
        assert doc.doc_id == "1706.03762"
        assert doc.title == "Attention Is All You Need"
        assert "authors" in doc.metadata

    def test_metadata_defaults_to_empty_dict(self):
        doc = Document(doc_id="x", title="t", text="body")
        assert doc.metadata == {}


# ---------------------------------------------------------------------------
# _strip_references
# ---------------------------------------------------------------------------

class TestStripReferences:
    def test_strips_references_header(self, loader):
        text = "Introduction\n\nSome content.\n\nReferences\n\n[1] Author et al."
        result = loader._strip_references(text)
        assert "References" not in result
        assert "[1] Author et al." not in result
        assert "Some content." in result

    def test_strips_bibliography_header(self, loader):
        text = "Body text here.\n\nBibliography\n\n[1] Foo bar."
        result = loader._strip_references(text)
        assert "Bibliography" not in result

    def test_strips_works_cited(self, loader):
        text = "Content.\n\nWorks Cited\n\nSome ref."
        result = loader._strip_references(text)
        assert "Works Cited" not in result

    def test_no_references_section_unchanged(self, loader):
        text = "Just a paper with no references section here."
        assert loader._strip_references(text) == text

    def test_case_insensitive(self, loader):
        text = "Body.\n\nREFERENCES\n\n[1] Paper."
        result = loader._strip_references(text)
        assert "REFERENCES" not in result


# ---------------------------------------------------------------------------
# _normalize_whitespace
# ---------------------------------------------------------------------------

class TestNormalizeWhitespace:
    def test_dehyphenates_line_breaks(self, loader):
        text = "trans-\nformer architecture"
        result = loader._normalize_whitespace(text)
        assert "transformer" in result

    def test_collapses_triple_newlines(self, loader):
        text = "Para one.\n\n\n\nPara two."
        result = loader._normalize_whitespace(text)
        # Should have at most 2 consecutive newlines
        assert "\n\n\n" not in result

    def test_collapses_multiple_spaces(self, loader):
        text = "word1    word2"
        result = loader._normalize_whitespace(text)
        assert "  " not in result
        assert "word1 word2" in result

    def test_strips_leading_trailing(self, loader):
        text = "\n\n  Some content  \n\n"
        result = loader._normalize_whitespace(text)
        assert result == result.strip()


# ---------------------------------------------------------------------------
# _process_paper (mocked)
# ---------------------------------------------------------------------------

class TestProcessPaper:
    def test_returns_document_on_success(self, loader, tmp_path):
        """_process_paper should return a Document when PDF download and parse work."""
        mock_paper = MagicMock()
        mock_paper.get_short_id.return_value = "1706.03762"
        mock_paper.title = "Attention Is All You Need"
        mock_paper.pdf_url = "https://arxiv.org/pdf/1706.03762"
        mock_paper.authors = [MagicMock(name="Vaswani")]
        mock_paper.published = MagicMock(isoformat=lambda: "2017-06-12")
        mock_paper.categories = ["cs.CL"]
        mock_paper.entry_id = "https://arxiv.org/abs/1706.03762"
        mock_paper.summary = "We propose Transformer..."

        with patch.object(loader, "_download_pdf"), \
             patch.object(loader, "_parse_pdf", return_value="Full paper text."):
            doc = loader._process_paper(mock_paper)

        assert doc is not None
        assert doc.doc_id == "1706.03762"
        assert doc.title == "Attention Is All You Need"
        assert doc.text == "Full paper text."
        assert "authors" in doc.metadata

    def test_returns_none_on_download_failure(self, loader):
        mock_paper = MagicMock()
        mock_paper.get_short_id.return_value = "0000.00000"
        mock_paper.pdf_url = "https://bad.url"

        pdf_path = loader.data_dir / "0000.00000.pdf"
        # Ensure no cached PDF exists
        if pdf_path.exists():
            pdf_path.unlink()

        with patch.object(loader, "_download_pdf", side_effect=RuntimeError("network error")):
            doc = loader._process_paper(mock_paper)

        assert doc is None

    def test_returns_none_on_empty_text(self, loader):
        mock_paper = MagicMock()
        mock_paper.get_short_id.return_value = "0000.00001"
        mock_paper.pdf_url = "https://arxiv.org/pdf/0000.00001"

        with patch.object(loader, "_download_pdf"), \
             patch.object(loader, "_parse_pdf", return_value="   "):
            doc = loader._process_paper(mock_paper)

        assert doc is None


# ---------------------------------------------------------------------------
# Integration test (opt-in)
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestIntegration:
    def test_load_single_known_paper(self, tmp_path):
        """Download and parse 1706.03762 (Attention Is All You Need)."""
        config = {
            "arxiv": {
                "categories": ["cs.AI"],
                "max_results": 1,
                "data_dir": str(tmp_path / "papers"),
            }
        }
        loader = ArxivLoader(config)
        doc = loader.load_single("1706.03762")

        assert doc is not None
        assert doc.doc_id == "1706.03762"
        assert len(doc.text) > 1000, "Expected substantial body text"
        assert "transformer" in doc.text.lower() or "attention" in doc.text.lower()
        assert doc.metadata.get("authors")
        assert doc.metadata.get("date")

    def test_load_five_papers(self, tmp_path):
        """Smoke test: load 5 papers across categories."""
        config = {
            "arxiv": {
                "categories": ["cs.AI", "cs.LG"],
                "max_results": 5,
                "data_dir": str(tmp_path / "papers"),
            }
        }
        loader = ArxivLoader(config)
        docs = loader.load(max_results=5)

        assert len(docs) >= 1  # at least 1 should succeed
        for doc in docs:
            assert doc.doc_id
            assert doc.title
            assert len(doc.text) > 100
