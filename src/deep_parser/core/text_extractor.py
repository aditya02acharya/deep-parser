"""
Text extractor with traditional and VL-based methods.

Strategy:
- For simple_text pages: Use PyMuPDF (fast)
- For complex layouts: Use VL model (handles multi-column, etc.)
- For image-based PDFs: Use VL model for OCR
"""

import logging
from typing import Optional

from deep_parser.llm.qwen_client import QwenVLClient
from deep_parser.models.prompts import get_ocr_prompt
from deep_parser.models.schema import BoundingBox, PageClassification, TextData

logger = logging.getLogger(__name__)


class TextExtractor:
    """
    Extract text from document pages.

    Uses traditional methods for simple pages and VL model
    for complex layouts or image-based PDFs.
    """

    def __init__(self, qwen_client: Optional[QwenVLClient] = None):
        """
        Initialize text extractor.

        Args:
            qwen_client: Qwen VL client for complex extraction
        """
        self.qwen_client = qwen_client

    def extract_text(
        self,
        page,
        classification: PageClassification,
        regions_to_exclude: Optional[list[BoundingBox]] = None,
    ) -> str:
        """
        Extract text from a page.

        Args:
            page: PyMuPDF page object
            classification: Page classification
            regions_to_exclude: Bounding boxes to exclude (tables, images, etc.)

        Returns:
            Extracted text
        """
        # Check if this is an image-based PDF
        if classification.is_image_based:
            return self._extract_with_ocr(page, classification)

        # Check extraction strategy
        if classification.extraction_strategy.value == "vl_full":
            return self._extract_with_vl(page, classification)

        # Check if page is simple enough for traditional extraction
        if classification.page_type.value == "simple_text":
            return self._extract_traditional(page, regions_to_exclude)

        # For complex layouts, use VL
        if classification.layout_complexity.value in ["moderate", "complex"]:
            return self._extract_with_vl(page, classification)

        # Default to traditional
        return self._extract_traditional(page, regions_to_exclude)

    def _extract_traditional(
        self,
        page,
        regions_to_exclude: Optional[list[BoundingBox]] = None,
    ) -> str:
        """
        Extract text using PyMuPDF (traditional method).

        Fast and reliable for simple single-column documents.
        """
        # Get all text
        text = page.get_text("text", flags=0)

        if not regions_to_exclude:
            return text

        # If we have regions to exclude, we need to do more precise extraction
        return self._extract_with_exclusions(page, regions_to_exclude)

    def _extract_with_exclusions(
        self,
        page,
        regions_to_exclude: list[BoundingBox],
    ) -> str:
        """
        Extract text while excluding specified regions.

        This is more complex - we extract text blocks and filter out
        those that overlap with excluded regions.
        """
        # Get text blocks with positions
        text_dict = page.get_text("dict")
        blocks = text_dict.get("blocks", [])

        extracted_lines = []

        for block in blocks:
            if block["type"] != 0:  # 0 is text
                continue

            # Get block bbox
            x0, y0, x1, y1 = block["bbox"]
            block_bbox = BoundingBox(
                x0_pdf=x0,
                y0_pdf=y0,
                x1_pdf=x1,
                y1_pdf=y1,
                x0_norm=x0 / page.rect.width,
                y0_norm=y0 / page.rect.height,
                x1_norm=x1 / page.rect.width,
                y1_norm=y1 / page.rect.height,
                page_width=page.rect.width,
                page_height=page.rect.height,
                page_rotation=page.rotation,
            )

            # Check if this block overlaps with any excluded region
            should_exclude = False
            for exclude_bbox in regions_to_exclude:
                if self._bboxes_overlap(block_bbox, exclude_bbox):
                    should_exclude = True
                    break

            if not should_exclude:
                # Extract text from this block
                for line in block.get("lines", []):
                    line_text = "".join([span["text"] for span in line.get("spans", [])])
                    if line_text.strip():
                        extracted_lines.append(line_text)

        return "\n".join(extracted_lines)

    def _extract_with_vl(
        self,
        page,
        classification: PageClassification,
    ) -> str:
        """
        Extract text using VL model for complex layouts.

        The VL model handles:
        - Multi-column layouts correctly
        - Irregular spacing
        - Reading order preservation
        """
        if not self.qwen_client:
            logger.warning("VL client not available, falling back to traditional extraction")
            return self._extract_traditional(page)

        from deep_parser.core.preprocessor import Preprocessor

        # Render page to image
        preprocessor = Preprocessor()
        page_image = preprocessor.render_page_as_image(page)

        # Use VL model for OCR/extraction
        prompt = """Extract all text from this document page.

Requirements:
1. Reading order: For multi-column layouts, read each column completely top-to-bottom before moving to the next column.
2. Accuracy: Extract text exactly as it appears. Do not correct or interpret.
3. Structure: Preserve paragraph structure and line breaks.
4. Tables: Extract tables in a readable format (e.g., as text with clear column alignment).
5. Section headers: Identify and preserve section headers.

Return JSON:
{
  "extracted_text": "full text in correct reading order",
  "has_tables": true/false,
  "reading_order": "column1_content...column2_content...",
  "confidence": 0.95
}
"""

        try:
            result = self.qwen_client.complete(
                image=page_image,
                prompt=prompt,
                response_format="json",
            )
            return result.get("extracted_text", "")
        except Exception as e:
            logger.error(f"VL text extraction failed: {e}")
            return self._extract_traditional(page)

    def _extract_with_ocr(
        self,
        page,
        classification: PageClassification,
    ) -> str:
        """
        Perform OCR on image-based PDFs using VL model.

        For scanned PDFs with no extractable text.
        """
        if not self.qwen_client:
            raise ValueError("VL client required for image-based PDFs")

        from deep_parser.core.preprocessor import Preprocessor

        # Render page to image
        preprocessor = Preprocessor()
        page_image = preprocessor.render_page_as_image(page)

        # Use OCR prompt
        prompt = get_ocr_prompt()

        try:
            result = self.qwen_client.complete(
                image=page_image,
                prompt=prompt,
                response_format="json",
            )
            return result.get("extracted_text", "")
        except Exception as e:
            logger.error(f"OCR failed: {e}")
            return ""

    def extract_text_from_region(
        self,
        page,
        bbox: BoundingBox,
        use_vl: bool = False,
    ) -> str:
        """
        Extract text from a specific region.

        Args:
            page: PyMuPDF page object
            bbox: Bounding box of region
            use_vl: Whether to use VL extraction

        Returns:
            Extracted text
        """
        if use_vl and self.qwen_client:
            from deep_parser.core.preprocessor import Preprocessor

            # Crop region and use VL
            preprocessor = Preprocessor()
            region_image = preprocessor.crop_region(page, bbox)

            prompt = "Extract all text from this image. Return only the extracted text, no JSON."
            result = self.qwen_client.complete(
                image=region_image,
                prompt=prompt,
                response_format="text",
            )
            return result if isinstance(result, str) else result.get("content", "")

        # Traditional extraction from region
        clip_rect = bbox.to_extraction_bbox()
        text = page.get_text("text", clip=clip_rect)
        return text

    def _bboxes_overlap(
        self,
        bbox1: BoundingBox,
        bbox2: BoundingBox,
        threshold: float = 0.1,
    ) -> bool:
        """
        Check if two bounding boxes overlap.

        Uses simple intersection check with threshold.
        """
        # Calculate intersection
        inter_x0 = max(bbox1.x0_pdf, bbox2.x0_pdf)
        inter_y0 = max(bbox1.y0_pdf, bbox2.y0_pdf)
        inter_x1 = min(bbox1.x1_pdf, bbox2.x1_pdf)
        inter_y1 = min(bbox1.y1_pdf, bbox2.y1_pdf)

        # Check if there's an intersection
        if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
            return False

        inter_area = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)

        # Calculate area of smaller bbox
        area1 = bbox1.area_pdf_points()
        area2 = bbox2.area_pdf_points()
        min_area = min(area1, area2)

        if min_area <= 0:
            return False

        overlap_ratio = inter_area / min_area
        return overlap_ratio > threshold

    def is_page_searchable(self, page) -> bool:
        """
        Check if a page has extractable text.

        Args:
            page: PyMuPDF page object

        Returns:
            True if page has extractable text
        """
        MIN_TEXT_THRESHOLD = 10
        text = page.get_text("text").strip()
        return len(text) >= MIN_TEXT_THRESHOLD

    def extract_text_blocks(
        self,
        page,
        include_bbox: bool = True,
    ) -> list[dict]:
        """
        Extract text blocks with position information.

        Args:
            page: PyMuPDF page object
            include_bbox: Whether to include bounding box in output

        Returns:
            List of text blocks with content and position
        """
        text_dict = page.get_text("dict")
        blocks = text_dict.get("blocks", [])

        result = []
        for block in blocks:
            if block["type"] != 0:  # 0 is text
                continue

            block_data = {
                "text": "".join([
                    span["text"]
                    for line in block.get("lines", [])
                    for span in line.get("spans", [])
                ]),
            }

            if include_bbox:
                block_data["bbox"] = block["bbox"]

            result.append(block_data)

        return result

    def get_font_info(self, page) -> list[dict]:
        """
        Get font information from page.

        Useful for identifying headers, footers, etc.
        """
        text_dict = page.get_text("dict")
        blocks = text_dict.get("blocks", [])

        font_info = []
        for block in blocks:
            if block["type"] != 0:
                continue

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    font_info.append({
                        "font": span.get("font", ""),
                        "size": span.get("size", 0),
                        "flags": span.get("flags", 0),
                        "text": span.get("text", ""),
                    })

        return font_info

    def detect_headers_by_font(
        self,
        page,
        min_size: float = 14.0,
    ) -> list[dict]:
        """
        Detect potential headers based on font size.

        Args:
            page: PyMuPDF page object
            min_size: Minimum font size to consider as header

        Returns:
            List of potential headers with text and position
        """
        text_dict = page.get_text("dict")
        blocks = text_dict.get("blocks", [])

        headers = []

        for block in blocks:
            if block["type"] != 0:
                continue

            for line in block.get("lines", []):
                max_size = max([
                    span.get("size", 0)
                    for span in line.get("spans", [])
                ])

                if max_size >= min_size:
                    text = "".join([span["text"] for span in line.get("spans", [])])
                    if text.strip():
                        headers.append({
                            "text": text.strip(),
                            "size": max_size,
                            "bbox": block["bbox"],
                        })

        return headers
