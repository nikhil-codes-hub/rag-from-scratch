"""
Debug Stage 1: Document Loading

Breakpoint suggestions:
  - Line with loader.load_local()       → see how PDFs are discovered
  - loader._parse_pdf()                 → step into PDF text extraction
  - loader._strip_references()          → see reference removal regex
  - loader._normalize_whitespace()      → see cleanup regexes

Set breakpoints in loader/arxiv_loader.py at:
  - Line 159: for pdf_path in pdf_files     (iterating local PDFs)
  - Line 162: text = self._parse_pdf(...)   (PDF parsing entry)
  - Line 267: with pdfplumber.open(...)     (pdfplumber extraction)
  - Line 280: match = self._REF_HEADERS...  (reference stripping)
"""
from dotenv import load_dotenv
load_dotenv()

import yaml
from pathlib import Path
from loader.arxiv_loader import ArxivLoader, Document

# Load config
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# --- SET BREAKPOINT HERE → step into load_local() ---
loader = ArxivLoader(config)
documents = loader.load_local()  # ← Step Into (F11) to trace PDF loading

# Inspect results
for doc in documents[:3]:
    print(f"Doc: {doc.doc_id}")
    print(f"  Title:       {doc.title}")
    print(f"  Text length: {len(doc.text)} chars")
    print(f"  First 150:   {doc.text[:150]}")
    print()

# --- Debug a single PDF parse ---
pdf_path = list(Path("data/papers").glob("*.pdf"))[0]
print(f"Debugging single PDF: {pdf_path.name}")

# SET BREAKPOINT HERE → step into _parse_pdf
raw_text = loader._parse_pdf(pdf_path)  # ← Step Into to see pdfplumber extraction

# SET BREAKPOINT HERE → inspect text before/after reference stripping
text_before_strip = raw_text
text_after_strip = loader._strip_references(raw_text)
chars_removed = len(text_before_strip) - len(text_after_strip)
print(f"  References stripped: {chars_removed} chars removed")

# SET BREAKPOINT HERE → inspect whitespace normalization
final_text = loader._normalize_whitespace(text_after_strip)
print(f"  Final text length: {len(final_text)} chars")
print("Done.")
