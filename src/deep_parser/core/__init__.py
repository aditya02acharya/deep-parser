"""Core extraction components."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

# Core component imports
from deep_parser.core.artifact_detector import PageArtifactDetector
from deep_parser.core.checkpoint import CheckpointManager
from deep_parser.core.document_loader import Document, DocumentLoader, check_pdf_encryption, is_pdf_searchable
from deep_parser.core.image_extractor import ImageExtractor
from deep_parser.core.page_classifier import PageClassifier, MultiStepPageClassifier
from deep_parser.core.preprocessor import Preprocessor
from deep_parser.core.section_parser import SectionParser
from deep_parser.core.table_extractor import TableExtractor
from deep_parser.core.text_extractor import TextExtractor

__all__ = [
    # Component classes
    "PageArtifactDetector",
    "CheckpointManager",
    "Document",
    "DocumentLoader",
    "ImageExtractor",
    "PageClassifier",
    "MultiStepPageClassifier",  # 2026: Multi-step focused pipeline
    "Preprocessor",
    "SectionParser",
    "TableExtractor",
    "TextExtractor",
    # Utility functions
    "check_pdf_encryption",
    "is_pdf_searchable",
]
