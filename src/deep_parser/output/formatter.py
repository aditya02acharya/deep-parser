"""
Output formatter for JSON schema compliance.

Formats parsed document data into the specified JSON structure.
"""

import logging
from datetime import datetime
from typing import Any

from deep_parser.models.schema import (
    DocumentMetadata,
    DocumentResult,
    PageContent,
    PageMetadata,
    Section,
    ContentItem,
    Artifact,
    FileType,
)

logger = logging.getLogger(__name__)


class OutputFormatter:
    """
    Format extraction results into the specified JSON schema.

    Ensures output compliance with the expected structure for RAG systems.
    """

    def format_document_result(
        self,
        source_file: str,
        file_type: FileType,
        pages: list[PageContent],
        metadata: dict[str, Any] | None = None,
    ) -> DocumentResult:
        """
        Format complete document result.

        Args:
            source_file: Source file path
            file_type: File type
            pages: List of page contents
            metadata: Additional metadata

        Returns:
            Complete DocumentResult
        """
        doc_metadata = DocumentMetadata(
            source_file=source_file,
            file_type=file_type,
            total_pages=len(pages),
            created_at=datetime.utcnow(),
            title=metadata.get("title") if metadata else None,
            author=metadata.get("author") if metadata else None,
            language=metadata.get("language", "en") if metadata else "en",
            languages_detected=metadata.get("languages_detected", []) if metadata else [],
            is_encrypted=metadata.get("is_encrypted", False) if metadata else False,
            has_watermark=metadata.get("has_watermark", False) if metadata else False,
        )

        return DocumentResult(
            document_metadata=doc_metadata,
            pages=pages,
        )

    def format_page_content(
        self,
        page_number: int,
        sections: list[Section],
        artifacts: list[Artifact],
        page_dims: tuple[float, float],
        rotation: int = 0,
        is_blank: bool = False,
        is_image_based: bool = False,
    ) -> PageContent:
        """
        Format single page content.

        Args:
            page_number: Page number (1-indexed)
            sections: List of sections
            artifacts: List of artifacts to exclude
            page_dims: Page dimensions (width, height) in PDF points
            rotation: Page rotation in degrees
            is_blank: Whether page is blank
            is_image_based: Whether page is image-based PDF

        Returns:
            PageContent object
        """
        width, height = page_dims

        page_metadata = PageMetadata(
            dimensions_pdf_points={"width": width, "height": height},
            rotation=rotation,
            is_blank=is_blank,
            is_image_based=is_image_based,
            artifacts_excluded=[a.artifact_type for a in artifacts],
        )

        return PageContent(
            page_number=page_number,
            page_metadata=page_metadata,
            sections=sections,
            artifacts=artifacts,
        )

    def to_json(self, result: DocumentResult, indent: int = 2) -> str:
        """
        Convert DocumentResult to JSON string.

        Args:
            result: Document result
            indent: JSON indentation

        Returns:
            JSON string
        """
        return result.model_dump_json(indent=indent, exclude_none=True)

    def to_dict(self, result: DocumentResult) -> dict[str, Any]:
        """
        Convert DocumentResult to dictionary.

        Args:
            result: Document result

        Returns:
            Dictionary representation
        """
        return result.model_dump(exclude_none=True)

    def format_content_item(
        self,
        content_type: str,
        reading_order: int,
        data: Any,
        bounding_box: Any = None,
        confidence: float = 1.0,
        extraction_method: str = "vl",
        validated: bool = False,
    ) -> ContentItem:
        """
        Format a content item.

        Args:
            content_type: Type of content
            reading_order: Reading order position
            data: Content data (TextData, TableData, or ImageData)
            bounding_box: Bounding box
            confidence: Confidence score
            extraction_method: Method used
            validated: Whether validated

        Returns:
            ContentItem object
        """
        from deep_parser.models.schema import ContentType, QualityScore

        quality = QualityScore(
            confidence=confidence,
            extraction_method=extraction_method,
            validated=validated,
        )

        return ContentItem(
            type=ContentType(content_type),
            reading_order=reading_order,
            bounding_box=bounding_box,
            quality=quality,
            data=data,
        )

    def format_section(
        self,
        header: str,
        level: int,
        hierarchy_path: list[str],
        content: list[ContentItem],
    ) -> Section:
        """
        Format a section.

        Args:
            header: Section header text
            level: Hierarchy level
            hierarchy_path: Full path from root
            content: Section content items

        Returns:
            Section object
        """
        return Section(
            header=header,
            level=level,
            hierarchy_path=hierarchy_path,
            content=content,
        )

    def format_artifact(
        self,
        artifact_type: str,
        bounding_box: Any,
        text: str | None = None,
    ) -> Artifact:
        """
        Format an artifact.

        Args:
            artifact_type: Type of artifact
            bounding_box: Bounding box
            text: Artifact text if any

        Returns:
            Artifact object
        """
        from deep_parser.models.schema import ArtifactType

        return Artifact(
            artifact_type=ArtifactType(artifact_type),
            bounding_box=bounding_box,
            text=text,
        )

    def create_summary(self, result: DocumentResult) -> dict[str, Any]:
        """
        Create a summary of the document result.

        Useful for logging and quick inspection.

        Args:
            result: Document result

        Returns:
            Summary dictionary
        """
        summary = {
            "source_file": result.document_metadata.source_file,
            "file_type": result.document_metadata.file_type.value,
            "total_pages": result.document_metadata.total_pages,
            "pages_processed": len(result.pages),
        }

        # Count content types
        content_counts = {}
        for page in result.pages:
            for section in page.sections:
                for item in section.content:
                    content_type = item.type.value
                    content_counts[content_type] = content_counts.get(content_type, 0) + 1

        summary["content_counts"] = content_counts

        # Count sections
        total_sections = sum(len(p.sections) for p in result.pages)
        summary["total_sections"] = total_sections

        # Count artifacts
        total_artifacts = sum(len(p.artifacts) for p in result.pages)
        summary["total_artifacts"] = total_artifacts

        return summary

    def validate_output(self, result: DocumentResult) -> list[str]:
        """
        Validate output for completeness and correctness.

        Args:
            result: Document result

        Returns:
            List of validation errors (empty if valid)
        """
        errors = []

        # Check metadata
        if not result.document_metadata.source_file:
            errors.append("Missing source_file in metadata")

        if result.document_metadata.total_pages != len(result.pages):
            errors.append(
                f"Page count mismatch: metadata says {result.document_metadata.total_pages}, "
                f"but {len(result.pages)} pages in result"
            )

        # Check each page
        for page in result.pages:
            if page.page_number < 1:
                errors.append(f"Invalid page number: {page.page_number}")

            # Check sections
            for section in page.sections:
                if not section.header:
                    errors.append(f"Section on page {page.page_number} has no header")

                if section.level < 1:
                    errors.append(f"Section has invalid level: {section.level}")

            # Check content items
            for section in page.sections:
                for item in section.content:
                    if item.reading_order < 1:
                        errors.append(
                            f"Content item has invalid reading_order: {item.reading_order}"
                        )

        return errors

    def filter_by_confidence(
        self,
        result: DocumentResult,
        min_confidence: float = 0.8,
    ) -> DocumentResult:
        """
        Filter content items by confidence threshold.

        Args:
            result: Document result
            min_confidence: Minimum confidence score

        Returns:
            Filtered DocumentResult
        """
        filtered_pages = []

        for page in result.pages:
            filtered_sections = []

            for section in page.sections:
                filtered_content = [
                    item
                    for item in section.content
                    if item.quality and item.quality.confidence >= min_confidence
                ]

                if filtered_content:
                    filtered_sections.append(
                        Section(
                            header=section.header,
                            level=section.level,
                            hierarchy_path=section.hierarchy_path,
                            content=filtered_content,
                        )
                    )

            filtered_pages.append(
                PageContent(
                    page_number=page.page_number,
                    page_metadata=page.page_metadata,
                    sections=filtered_sections,
                    artifacts=page.artifacts,
                )
            )

        return DocumentResult(
            document_metadata=result.document_metadata,
            pages=filtered_pages,
        )

    def merge_continuations(
        self,
        result: DocumentResult,
    ) -> DocumentResult:
        """
        Merge content that continues across pages.

        For tables and sections that span multiple pages.

        Args:
            result: Document result

        Returns:
            DocumentResult with merged continuations
        """
        # Implementation would merge tables and sections
        # that have spans_pages=True or continuation metadata

        # For now, return as-is
        # In production, implement merging logic
        return result
