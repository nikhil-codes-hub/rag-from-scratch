"""
Pytest configuration.

Test ordering matters here: sentence_transformers import-time initialization
can corrupt FAISS OMP thread state when tests run in alphabetical order
(test_embeddings before test_retriever). Explicit ordering fixes this.
"""

import pytest


def pytest_collection_modifyitems(items):
    """Run retriever/index tests before embedding mock tests."""
    ORDER = [
        "test_loader",
        "test_chunking",
        "test_retriever",
        "test_reranker",
        "test_embeddings",
    ]

    def sort_key(item):
        for i, name in enumerate(ORDER):
            if name in item.nodeid:
                return i
        return len(ORDER)

    items.sort(key=sort_key)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests (deselect with -m 'not integration')"
    )
