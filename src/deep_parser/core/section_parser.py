"""
Section parser with VL-assisted hierarchy extraction.

Extracts document structure with:
- Section headers
- Hierarchy levels
- Content association
"""

import logging
from typing import Optional

from deep_parser.llm.qwen_client import QwenVLClient
from deep_parser.models.prompts import get_section_hierarchy_prompt
from deep_parser.models.schema import (
    BoundingBox,
    ContentType,
    Section,
    ContentItem,
)

logger = logging.getLogger(__name__)


class SectionParser:
    """
    Parse document section hierarchy using VL assistance.

    Uses VL-detected headers from page classification to build
    the document structure tree.
    """

    def __init__(self, qwen_client: Optional[QwenVLClient] = None):
        """
        Initialize section parser.

        Args:
            qwen_client: Optional Qwen VL client for validation
        """
        self.qwen_client = qwen_client

    def extract_sections(
        self,
        classification_header_regions: list[dict],
        page_width: float,
        page_height: float,
        page_number: int = 1,
    ) -> tuple[list[Section], list[float]]:
        """
        Extract sections from VL-detected header regions.

        Args:
            classification_header_regions: Headers from page classification
            page_width: Page width in PDF points
            page_height: Page height in PDF points
            page_number: Page number for reference

        Returns:
            Tuple of (list of sections with hierarchy, list of header y-positions)
        """
        if not classification_header_regions:
            return [], []

        # Parse header regions into structured format
        headers = self._parse_headers(
            classification_header_regions, page_width, page_height
        )

        # Build hierarchy
        sections, header_y_positions = self._build_hierarchy(headers)

        return sections, header_y_positions

    def _parse_headers(
        self,
        header_regions: list[dict],
        page_width: float,
        page_height: float,
    ) -> list[dict]:
        """Parse VL-detected headers into structured format"""
        headers = []

        for header_data in header_regions:
            bbox_data = header_data.get("bbox", [])
            if len(bbox_data) == 4:
                x0_norm, y0_norm, x1_norm, y1_norm = bbox_data
                bbox = BoundingBox(
                    x0_pdf=x0_norm * page_width,
                    y0_pdf=y0_norm * page_height,
                    x1_pdf=x1_norm * page_width,
                    y1_pdf=y1_norm * page_height,
                    x0_norm=x0_norm,
                    y0_norm=y0_norm,
                    x1_norm=x1_norm,
                    y1_norm=y1_norm,
                    page_width=page_width,
                    page_height=page_height,
                    page_rotation=0,
                )

                headers.append({
                    "text": header_data.get("text", ""),
                    "level": header_data.get("level", 1),
                    "bbox": bbox,
                    "y_position": bbox.y0_pdf,  # For sorting and content association
                })

        # Sort by vertical position (top to bottom)
        headers.sort(key=lambda h: h["y_position"])

        return headers

    def _build_hierarchy(self, headers: list[dict]) -> tuple[list[Section], list[float]]:
        """
        Build section hierarchy from headers.

        Creates the hierarchy_path for each section based on level.

        Returns:
            Tuple of (sections list, header y_positions list)
        """
        sections = []
        header_y_positions = []  # Track y positions for content association
        hierarchy_stack: list[dict] = []  # Stack of active sections by level

        for header in headers:
            level = header["level"]
            text = header["text"]
            bbox = header["bbox"]

            # Update hierarchy stack
            # Remove any sections at or below this level
            hierarchy_stack = [h for h in hierarchy_stack if h["level"] < level]

            # Build hierarchy path
            hierarchy_path = [h["text"] for h in hierarchy_stack]
            hierarchy_path.append(text)

            # Create section
            section = Section(
                header=text,
                level=level,
                hierarchy_path=hierarchy_path,
                content=[],  # Content will be associated separately
                header_bbox=bbox,  # Store header bbox for range-based association
            )

            sections.append(section)
            header_y_positions.append(header["y_position"])

            # Add to stack
            hierarchy_stack.append({
                "level": level,
                "text": text,
            })

        return sections, header_y_positions

    def associate_content_with_sections(
        self,
        sections: list[Section],
        content_items: list[ContentItem],
        classification,
        header_y_positions: list[float] | None = None,
    ) -> list[Section]:
        """
        Associate content items with their parent sections.

        Args:
            sections: Section definitions
            content_items: Content items to associate
            classification: Page classification with reading order
            header_y_positions: Y-positions of section headers (for proper association)

        Returns:
            Sections with associated content
        """
        if not sections:
            # No sections, put all content in a default section
            default_section = Section(
                header="Content",
                level=1,
                hierarchy_path=["Content"],
                content=content_items,
            )
            return [default_section]

        # 2026: Use bbox-based range association for more accurate section assignment
        # This handles multi-header pages and content that spans multiple sections

        # Build section ranges from header bboxes
        # Each section "owns" content from its header to the next header's y position
        section_ranges = []
        for i, section in enumerate(sections):
            if section.header_bbox:
                y_start = section.header_bbox.y0_pdf
                # End is next section's header y, or page bottom
                if i + 1 < len(sections) and sections[i + 1].header_bbox:
                    y_end = sections[i + 1].header_bbox.y0_pdf
                else:
                    # Last section - use page height from header bbox
                    y_end = section.header_bbox.page_height
                section_ranges.append((y_start, y_end))
            elif header_y_positions and i < len(header_y_positions):
                # Fallback to y_positions if header_bbox is not available
                y_start = header_y_positions[i]
                if i + 1 < len(header_y_positions):
                    y_end = header_y_positions[i + 1]
                else:
                    y_end = header_y_positions[i] + 1000  # Arbitrary large value
                section_ranges.append((y_start, y_end))
            else:
                # No bbox info available - use simple heuristic
                section_ranges.append((float('-inf'), float('inf')))

        # For each content item, find its section based on bbox overlap
        for item in content_items:
            if not item.bounding_box:
                # No bbox, associate with last section
                if sections:
                    sections[-1].content.append(item)
                continue

            # Find section whose range contains this content
            content_y = item.bounding_box.y0_pdf
            parent_section = None

            for i, (y_start, y_end) in enumerate(section_ranges):
                if y_start <= content_y < y_end:
                    parent_section = sections[i]
                    break

            # If no section found (edge case), use last section
            if parent_section is None:
                parent_section = sections[-1] if sections else None

            if parent_section:
                parent_section.content.append(item)

        return sections

    def validate_hierarchy_with_vl(
        self,
        page_image: bytes,
        sections: list[Section],
    ) -> list[Section]:
        """
        Validate section hierarchy with VL model for ambiguous cases.

        Args:
            page_image: Page image
            sections: Tentative section hierarchy

        Returns:
            Validated/updated sections
        """
        if not self.qwen_client:
            return sections

        # Build summary for VL validation
        sections_summary = "\n".join([
            f"Level {s.level}: {s.header} (path: {' > '.join(s.hierarchy_path)})"
            for s in sections
        ])

        prompt = f"""Review this document section hierarchy and validate if it's correct.

Current hierarchy:
{sections_summary}

Check for:
- Correct level assignments (should increase in steps of 1)
- Logical hierarchy (subsections under correct parents)
- Missing headers

Return JSON:
{{
  "is_valid": true,
  "issues": ["list any issues"],
  "corrected_sections": [
    {{"header": "...", "level": 1, "parent": null}},
    {{"header": "...", "level": 2, "parent": "parent header"}}
  ]
}}

If valid, return is_valid: true and empty issues."""

        try:
            result = self.qwen_client.complete(
                prompt=prompt,
                image=page_image,
                response_format="json",
            )

            if result.get("is_valid"):
                return sections

            # Apply corrections if provided
            corrections = result.get("corrected_sections", [])
            if corrections:
                return self._apply_corrections(corrections, sections)

        except Exception as e:
            logger.warning(f"VL hierarchy validation failed: {e}")

        return sections

    def _apply_corrections(
        self,
        corrections: list[dict],
        sections: list[Section],
    ) -> list[Section]:
        """Apply VL corrections to section hierarchy"""
        # Build a map of sections by header for easy lookup
        section_map = {s.header: s for s in sections}

        corrected_sections = []
        parent_stack = []

        for correction in corrections:
            header = correction["header"]
            level = correction["level"]
            parent = correction.get("parent")

            # Find or create section
            if header in section_map:
                section = section_map[header]
                section.level = level
            else:
                section = Section(
                    header=header,
                    level=level,
                    hierarchy_path=[],
                    content=[],
                )

            # Build hierarchy path
            if parent:
                # Find parent section
                parent_section = section_map.get(parent)
                if parent_section:
                    section.hierarchy_path = parent_section.hierarchy_path + [header]
                else:
                    section.hierarchy_path = [header]
            else:
                section.hierarchy_path = [header]

            corrected_sections.append(section)

        # Preserve content from original sections
        for original in sections:
            for corrected in corrected_sections:
                if original.header == corrected.header:
                    corrected.content = original.content
                    break

        return corrected_sections

    def extract_section_boundaries(
        self,
        sections: list[Section],
        page_height: float,
    ) -> dict:
        """
        Calculate the vertical boundaries of each section.

        Returns:
            Dict mapping section header to (y_start, y_end) bounds
        """
        boundaries = {}

        for i, section in enumerate(sections):
            # Start is the section header position
            # End is the next section's header, or page bottom
            if i + 1 < len(sections):
                # This is approximate - you'd need actual header positions
                pass

            # For now, return empty dict
            # In production, you'd track header y positions

        return boundaries

    def merge_sections_across_pages(
        self,
        all_pages_sections: list[list[Section]],
    ) -> list[Section]:
        """
        Merge sections that span multiple pages.

        Detects when a section continues from one page to the next
        and merges them appropriately.
        """
        if not all_pages_sections:
            return []

        # Start with first page sections
        merged_sections = all_pages_sections[0][:]

        for page_sections in all_pages_sections[1:]:
            # Check if last section of previous page continues
            if not page_sections:
                continue

            if merged_sections and page_sections:
                last_section = merged_sections[-1]
                first_new_section = page_sections[0]

                # Check if they might be the same section
                # (similar header, or first page section has no content yet)
                if (
                    last_section.header == first_new_section.header
                    or not last_section.content
                ):
                    # Merge content
                    last_section.content.extend(first_new_section.content)
                    # Add remaining sections
                    merged_sections.extend(page_sections[1:])
                else:
                    # No merge, add all new sections
                    merged_sections.extend(page_sections)
            else:
                merged_sections.extend(page_sections)

        return merged_sections
