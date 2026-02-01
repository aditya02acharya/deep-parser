"""Data models and prompts."""

from deep_parser.models.prompts import (
    # Hybrid approach: Reasoning model prompt (2026)
    get_reasoning_classification_prompt,
    # Focused single-purpose prompts (2026)
    get_page_type_prompt,
    get_column_detection_prompt,
    get_table_detection_prompt,
    get_header_detection_prompt,
    get_image_detection_prompt,
    get_strategy_selection_prompt,
    # Legacy prompts (for backward compatibility)
    get_page_classification_prompt,
    get_table_extraction_prompt,
    get_reading_order_prompt,
    get_image_description_prompt,
    get_artifact_detection_prompt,
    get_section_hierarchy_prompt,
    get_ocr_prompt,
    get_cross_page_table_validation_prompt,
)
from deep_parser.models.schema import (
    # Bounding box
    BoundingBox,

    # File and document types
    FileType,
    DocumentMetadata,
    DocumentResult,

    # Page types
    PageType,
    PageMetadata,
    PageClassification,

    # Content types
    ContentType,
    ContentItem,
    TextData,
    TableData,
    ImageData,

    # Table structure
    TableStructure,
    MergedCell,

    # Artifacts
    Artifact,
    ArtifactType,

    # Sections
    Section,

    # Image types
    ImageType,

    # Layout complexity
    LayoutComplexity,

    # Extraction strategy
    ExtractionStrategy,

    # Quality
    QualityScore,

    # Reading order
    Column,
    ReadingOrderItem,
)

__all__ = [
    # Prompts
    "get_page_classification_prompt",
    "get_table_extraction_prompt",
    "get_reading_order_prompt",
    "get_image_description_prompt",
    "get_artifact_detection_prompt",
    "get_section_hierarchy_prompt",
    "get_ocr_prompt",

    # Schema
    "BoundingBox",
    "FileType",
    "DocumentMetadata",
    "DocumentResult",
    "PageType",
    "PageMetadata",
    "PageClassification",
    "ContentType",
    "ContentItem",
    "TextData",
    "TableData",
    "ImageData",
    "TableStructure",
    "MergedCell",
    "Artifact",
    "ArtifactType",
    "Section",
    "ImageType",
    "LayoutComplexity",
    "ExtractionStrategy",
    "QualityScore",
    "Column",
    "ReadingOrderItem",
]
