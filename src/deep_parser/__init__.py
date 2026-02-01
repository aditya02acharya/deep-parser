"""
Deep Parser - Multi-modal document parser for RAG preprocessing.

This package provides high-quality document parsing with VL-first extraction.

2026 Updates:
- Async support with semaphore-based rate limiting
- Parallel page processing for improved throughput
"""

from __future__ import annotations

__version__ = "0.1.0"

# Lazy imports for better performance and circular import safety
# These are only imported when actually accessed
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deep_parser.main import DocumentParser, parse_document, parse_document_async
    from deep_parser.models.schema import (
        BoundingBox,
        DocumentResult,
        PageClassification,
        TableData,
        ImageData,
        TextData,
        FileType,
        ContentType,
        Section,
        QualityScore,
    )

# Direct imports for commonly used classes
from deep_parser.models.schema import FileType, ContentType
from deep_parser.main import DocumentParser, parse_document, parse_document_async

__all__ = [
    "__version__",
    # Main API (sync and async)
    "DocumentParser",
    "parse_document",
    "parse_document_async",
    # Common models (direct imports for type checking)
    "FileType",
    "ContentType",
    # Full model exports (available via import for type checking)
    "BoundingBox",
    "DocumentResult",
    "PageClassification",
    "TableData",
    "ImageData",
    "TextData",
    "Section",
    "QualityScore",
]
