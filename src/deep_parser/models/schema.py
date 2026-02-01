"""
Data models for the document parser.

All models use Pydantic v2 for validation and include bounding box support
with dual coordinate systems (PDF points and normalized).

Updated for 2026: timezone-aware datetimes, computed fields, and Pydantic v3 compatibility.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, computed_field


class BoundingBox(BaseModel):
    """
    Bounding box with dual coordinate system for maximum compatibility.

    PDF Point coordinates are PRIMARY for extraction operations.
    Normalized coordinates (0.0-1.0) are for cross-document compatibility.
    """

    # PDF Point coordinates (72 DPI default, from PyMuPDF)
    # This is the PRIMARY coordinate system for extraction
    x0_pdf: float = Field(description="Left edge in PDF points")
    y0_pdf: float = Field(description="Top edge in PDF points")
    x1_pdf: float = Field(description="Right edge in PDF points")
    y1_pdf: float = Field(description="Bottom edge in PDF points")

    # Normalized coordinates (0.0 to 1.0) for cross-document compatibility
    x0_norm: float = Field(ge=0.0, le=1.0, description="Left edge as fraction of page width")
    y0_norm: float = Field(ge=0.0, le=1.0, description="Top edge as fraction of page height")
    x1_norm: float = Field(ge=0.0, le=1.0, description="Right edge as fraction of page width")
    y1_norm: float = Field(ge=0.0, le=1.0, description="Bottom edge as fraction of page height")

    # Page reference for reconstruction
    page_width: float = Field(description="Page width in PDF points")
    page_height: float = Field(description="Page height in PDF points")
    page_rotation: int = Field(default=0, ge=0, le=360, description="Page rotation in degrees")

    @computed_field
    @property
    def width_pdf(self) -> float:
        """Width in PDF points."""
        return self.x1_pdf - self.x0_pdf

    @computed_field
    @property
    def height_pdf(self) -> float:
        """Height in PDF points."""
        return self.y1_pdf - self.y0_pdf

    @computed_field
    @property
    def width_norm(self) -> float:
        """Width as fraction of page width."""
        return self.x1_norm - self.x0_norm

    @computed_field
    @property
    def height_norm(self) -> float:
        """Height as fraction of page height."""
        return self.y1_norm - self.y0_norm

    @computed_field
    @property
    def center_x_pdf(self) -> float:
        """Center X coordinate in PDF points."""
        return (self.x0_pdf + self.x1_pdf) / 2

    @computed_field
    @property
    def center_y_pdf(self) -> float:
        """Center Y coordinate in PDF points."""
        return (self.y0_pdf + self.y1_pdf) / 2

    def to_extraction_bbox(self) -> tuple[float, float, float, float]:
        """Returns bbox in format PyMuPDF expects for rect extraction"""
        return (self.x0_pdf, self.y0_pdf, self.x1_pdf, self.y1_pdf)

    def to_normalized_dict(self) -> dict[str, Any]:
        """For API responses and cross-system usage"""
        return {
            "x0": self.x0_norm,
            "y0": self.y0_norm,
            "x1": self.x1_norm,
            "y1": self.y1_norm,
            "coordinate_system": "normalized",
        }

    def to_pdf_points_dict(self) -> dict[str, Any]:
        """For PDF operations"""
        return {
            "x0": self.x0_pdf,
            "y0": self.y0_pdf,
            "x1": self.x1_pdf,
            "y1": self.y1_pdf,
            "coordinate_system": "pdf_points",
        }

    def area_pdf_points(self) -> float:
        """Area in PDF points"""
        return (self.x1_pdf - self.x0_pdf) * (self.y1_pdf - self.y0_pdf)

    def area_normalized(self) -> float:
        """Area in normalized coordinates"""
        return (self.x1_norm - self.x0_norm) * (self.y1_norm - self.y0_norm)


class FileType(str, Enum):
    """Supported document file types"""
    PDF = "pdf"
    PPTX = "pptx"
    DOCX = "docx"
    HTML = "html"


class PageType(str, Enum):
    """Page layout classification types"""
    SIMPLE_TEXT = "simple_text"
    COMPLEX_LAYOUT = "complex_layout"
    TABLE_DOMINANT = "table_dominant"
    IMAGE_DOMINANT = "image_dominant"
    MIXED = "mixed"
    BLANK = "blank"


class ContentType(str, Enum):
    """Content types that can appear on a page"""
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    CHART = "chart"
    DIAGRAM = "diagram"
    FOOTNOTE = "footnote"
    REFERENCE = "reference"


class LayoutComplexity(str, Enum):
    """Layout complexity levels"""
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class ExtractionStrategy(str, Enum):
    """Extraction strategy based on page classification"""
    TRADITIONAL_SIMPLE = "traditional_simple"
    VL_FULL = "vl_full"
    HYBRID_TABLES = "hybrid_tables"
    HYBRID_IMAGES = "hybrid_images"


class ArtifactType(str, Enum):
    """Page artifacts to exclude from content"""
    HEADER = "header"
    FOOTER = "footer"
    PAGE_NUMBER = "page_number"
    WATERMARK = "watermark"


class ImageType(str, Enum):
    """Types of images detected in documents"""
    CHART = "chart"
    DIAGRAM = "diagram"
    LOGO = "logo"
    PHOTO = "photo"
    SCREENSHOT = "screenshot"


class QualityScore(BaseModel):
    """Quality and confidence metrics for extraction results"""
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0-1")
    extraction_method: Literal["vl", "traditional", "hybrid"]
    validated: bool = Field(default=False, description="Whether result was validated")
    error_message: str | None = Field(default=None, description="Error message if extraction failed")


class TableStructure(BaseModel):
    """Detailed table structure information"""
    has_header_row: bool = Field(default=False)
    has_header_column: bool = Field(default=False, description="First column is stub header")
    multi_level_headers: bool = Field(default=False, description="Headers span multiple rows")
    has_merged_cells: bool = Field(default=False)
    has_rotated_text: bool = Field(default=False, description="Contains vertical/rotated headers")
    orientation: int = Field(default=0, ge=0, le=360, description="Table rotation in degrees")
    spans_multiple_columns: bool = Field(default=False, description="Table wider than one doc column")
    has_nested_tables: bool = Field(default=False)
    appears_truncated: bool = Field(default=False, description="Table cut off at page edge")

    @computed_field
    @property
    def is_complex(self) -> bool:
        """Check if table has any complex features."""
        return any([
            self.multi_level_headers,
            self.has_merged_cells,
            self.has_rotated_text,
            self.has_nested_tables,
            self.spans_multiple_columns,
        ])


class MergedCell(BaseModel):
    """Represents a merged cell region"""
    row_start: int = Field(ge=0)
    row_end: int = Field(ge=0)
    col_start: int = Field(ge=0)
    col_end: int = Field(ge=0)

    @computed_field
    @property
    def row_span(self) -> int:
        """Number of rows spanned."""
        return self.row_end - self.row_start

    @computed_field
    @property
    def col_span(self) -> int:
        """Number of columns spanned."""
        return self.col_end - self.col_start


class TableData(BaseModel):
    """Complete table data with structure"""
    table_structure: TableStructure
    rows: list[list[str]]
    header_rows: list[int] = Field(default_factory=list, description="Row indices that are headers")
    header_columns: list[int] = Field(default_factory=list, description="Column indices that are headers")
    merged_cells: list[MergedCell] = Field(default_factory=list)
    multi_level_structure: str | None = Field(default=None, description="Description of header hierarchy")
    caption: str | None = Field(default=None)
    semantic_description: str | None = Field(default=None, description="Human-readable summary for RAG")
    bounding_box: BoundingBox
    spans_pages: bool = Field(default=False)
    continued_from_page: int | None = Field(default=None)
    continues_on_page: int | None = Field(default=None)

    @computed_field
    @property
    def row_count(self) -> int:
        """Total number of rows."""
        return len(self.rows)

    @computed_field
    @property
    def col_count(self) -> int:
        """Total number of columns (assuming uniform)."""
        return len(self.rows[0]) if self.rows else 0

    @computed_field
    @property
    def has_content(self) -> bool:
        """Check if table has any content."""
        return self.row_count > 0 and self.col_count > 0


class ImageData(BaseModel):
    """Extracted image data"""
    image_type: ImageType
    bounding_box: BoundingBox
    caption: str | None = Field(default=None)
    semantic_description: str | None = Field(default=None, description="VL-generated description")
    file_path: str | None = Field(default=None, description="Path to saved image file")
    has_caption: bool = Field(default=False)

    @computed_field
    @property
    def has_file(self) -> bool:
        """Check if image file was saved."""
        return self.file_path is not None


class TextData(BaseModel):
    """Extracted text content"""
    text: str
    bounding_box: BoundingBox | None = Field(default=None)

    @computed_field
    @property
    def word_count(self) -> int:
        """Count words in text."""
        return len(self.text.split())

    @computed_field
    @property
    def char_count(self) -> int:
        """Count characters in text."""
        return len(self.text)


class ContentItem(BaseModel):
    """Generic content item (text, table, or image)"""
    type: ContentType
    reading_order: int = Field(description="Reading order position for RAG")
    bounding_box: BoundingBox | None = Field(default=None)
    quality: QualityScore | None = Field(default=None)

    # Polymorphic data - only one should be set based on type
    data: TextData | TableData | ImageData | None = Field(default=None)

    @computed_field
    @property
    def has_quality_info(self) -> bool:
        """Check if quality information is available."""
        return self.quality is not None


class Artifact(BaseModel):
    """Page artifact to exclude from content"""
    artifact_type: ArtifactType
    bounding_box: BoundingBox
    text: str | None = Field(default=None)


class Column(BaseModel):
    """Document column definition"""
    id: int = Field(ge=1)
    bbox: BoundingBox


class ReadingOrderItem(BaseModel):
    """Content block in reading order"""
    id: int = Field(ge=1)
    column_id: int = Field(ge=1)
    bbox: BoundingBox
    type: ContentType
    preview: str = Field(default="", description="First few words for identification")


class PageMetadata(BaseModel):
    """Metadata for a single page"""
    dimensions_pdf_points: dict[str, float] = Field(description="{'width': float, 'height': float}")
    rotation: int = Field(default=0, ge=0, le=360)
    is_blank: bool = Field(default=False)
    is_image_based: bool = Field(default=False, description="Scanned/image PDF with no extractable text")
    artifacts_excluded: list[ArtifactType] = Field(default_factory=list)

    @computed_field
    @property
    def page_area(self) -> float:
        """Page area in PDF points."""
        w = self.dimensions_pdf_points.get("width", 0)
        h = self.dimensions_pdf_points.get("height", 0)
        return w * h


class Section(BaseModel):
    """Document section with hierarchy"""
    header: str
    level: int = Field(ge=1, description="Hierarchy level (1=top, 2=subsection)")
    hierarchy_path: list[str] = Field(default_factory=list, description="Full path from root")
    content: list[ContentItem] = Field(default_factory=list)
    header_bbox: BoundingBox | None = Field(default=None, description="Bounding box of the section header")

    @computed_field
    @property
    def content_count(self) -> int:
        """Number of content items in section."""
        return len(self.content)

    @computed_field
    @property
    def hierarchy_depth(self) -> int:
        """Depth of hierarchy path."""
        return len(self.hierarchy_path)


class PageContent(BaseModel):
    """Content extracted from a single page"""
    page_number: int = Field(ge=1)
    page_metadata: PageMetadata
    sections: list[Section] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)

    @computed_field
    @property
    def section_count(self) -> int:
        """Number of sections on page."""
        return len(self.sections)

    @computed_field
    @property
    def total_content_items(self) -> int:
        """Total number of content items across all sections."""
        return sum(len(section.content) for section in self.sections)


class DocumentMetadata(BaseModel):
    """Metadata for the entire document"""
    source_file: str
    file_type: FileType
    total_pages: int = Field(ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    title: str | None = Field(default=None)
    author: str | None = Field(default=None)
    language: str = Field(default="en")
    languages_detected: list[str] = Field(default_factory=list)
    is_encrypted: bool = Field(default=False)
    has_watermark: bool = Field(default=False)

    @computed_field
    @property
    def file_extension(self) -> str:
        """File extension without dot."""
        return self.source_file.split(".")[-1].lower() if "." in self.source_file else ""

    @computed_field
    @property
    def file_stem(self) -> str:
        """File name without extension."""
        parts = self.source_file.split("/")
        name = parts[-1] if parts else self.source_file
        return name.rsplit(".", 1)[0] if "." in name else name


class PageClassification(BaseModel):
    """
    VL-based page classification result.
    This is the critical first step that determines extraction strategy.

    2026: Added reasoning tracking for Qwen3 VL Reasoning model.
    """
    page_type: PageType
    content_types: list[ContentType]
    layout_complexity: LayoutComplexity

    # Column structure for reading order
    column_count: int = Field(ge=1)
    columns: list[Column] = Field(default_factory=list)

    # Reading order for all content
    reading_order: list[ReadingOrderItem] = Field(default_factory=list)

    # Artifacts to exclude
    artifacts_to_exclude: list[Artifact] = Field(default_factory=list)

    # Table regions with detailed info
    table_regions: list[dict] = Field(
        default_factory=list,
        description="Table detections with bbox and structure hints",
    )

    # Image regions
    image_regions: list[dict] = Field(
        default_factory=list,
        description="Image detections with bbox and type",
    )

    # Section header regions
    header_regions: list[dict] = Field(
        default_factory=list,
        description="Section headers with bbox, text, level",
    )

    # Is this an image-based PDF?
    is_image_based: bool = Field(default=False)

    # Extraction strategy recommendation
    extraction_strategy: ExtractionStrategy

    # Raw VL response for debugging
    raw_response: dict[str, Any] | None = Field(default=None)

    # 2026: Reasoning/Thinking tracking from Qwen3 VL Reasoning
    reasoning: str | None = Field(
        default=None,
        description="Full reasoning text from Qwen3 VL thinking process",
    )
    reasoning_summary: str | None = Field(
        default=None,
        description="Brief summary of the reasoning",
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Confidence score for this classification",
    )

    # Cross-page context tracking (2026)
    continues_from_page: int | None = Field(
        default=None,
        description="If content continues from previous page, which page?",
    )
    continues_to_page: int | None = Field(
        default=None,
        description="If content continues to next page, which page?",
    )
    active_sections: list[str] = Field(
        default_factory=list,
        description="Section names that are active on this page",
    )

    @computed_field
    @property
    def has_tables(self) -> bool:
        """Check if page has any tables."""
        return len(self.table_regions) > 0

    @computed_field
    @property
    def has_images(self) -> bool:
        """Check if page has any images."""
        return len(self.image_regions) > 0

    @computed_field
    @property
    def has_artifacts(self) -> bool:
        """Check if page has any artifacts to exclude."""
        return len(self.artifacts_to_exclude) > 0


class DocumentResult(BaseModel):
    """Complete parsed document result"""
    document_metadata: DocumentMetadata
    pages: list[PageContent]

    @computed_field
    @property
    def total_sections(self) -> int:
        """Total number of sections across all pages."""
        return sum(len(page.sections) for page in self.pages)

    @computed_field
    @property
    def total_content_items(self) -> int:
        """Total number of content items across all pages."""
        return sum(page.total_content_items for page in self.pages)

    @computed_field
    @property
    def is_empty(self) -> bool:
        """Check if document has any extracted content."""
        return self.total_content_items == 0

    @computed_field
    @property
    def content_types_summary(self) -> dict[str, int]:
        """Summary of content types across document."""
        summary: dict[str, int] = {}
        for page in self.pages:
            for section in page.sections:
                for item in section.content:
                    ct = item.type.value
                    summary[ct] = summary.get(ct, 0) + 1
        return summary
