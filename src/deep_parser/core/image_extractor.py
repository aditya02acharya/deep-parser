"""
Image extractor with VL-based classification and description.

Extracts images from documents and:
- Classifies type (chart, diagram, logo, photo, screenshot)
- Generates semantic description using VL
- Saves images to disk
"""

import logging
from pathlib import Path
from typing import Optional

from deep_parser.llm.qwen_client import QwenVLClient
from deep_parser.models.prompts import get_image_description_prompt
from deep_parser.models.schema import BoundingBox, ImageData, ImageType

logger = logging.getLogger(__name__)


class ImageExtractor:
    """
    Extract and analyze images from documents.

    Uses VL-detected image regions from page classification.
    """

    def __init__(
        self,
        qwen_client: QwenVLClient,
        output_dir: Optional[Path] = None,
    ):
        """
        Initialize image extractor.

        Args:
            qwen_client: Qwen VL client for image analysis
            output_dir: Directory for saved images
        """
        self.qwen_client = qwen_client
        self.output_dir = output_dir or Path("./output/images")

    def extract_images(
        self,
        page,
        classification,
        doc_name: str,
        page_number: int,
        page_image: bytes | None = None,
        img_width: int | None = None,
        img_height: int | None = None,
    ) -> list[ImageData]:
        """
        Extract images from a page.

        Args:
            page: PyMuPDF page object
            classification: Page classification with image regions
            doc_name: Document name for file naming
            page_number: Page number
            page_image: Optional pre-rendered page image (avoids re-rendering)
            img_width: Optional image width in pixels
            img_height: Optional image height in pixels

        Returns:
            List of extracted image data
        """
        # Get image regions from classification
        image_regions = classification.image_regions

        if not image_regions:
            return []

        images = []

        for idx, region in enumerate(image_regions):
            try:
                image_data = self._extract_single_image(
                    page, region, doc_name, page_number, idx,
                    page_image, img_width, img_height
                )
                if image_data:
                    images.append(image_data)
            except Exception as e:
                logger.error(f"Failed to extract image {idx} from page {page_number}: {e}")

        return images

    def _extract_single_image(
        self,
        page,
        region: dict,
        doc_name: str,
        page_number: int,
        index: int,
        page_image: bytes | None = None,
        img_width: int | None = None,
        img_height: int | None = None,
    ) -> Optional[ImageData]:
        """Extract a single image from a region"""
        from deep_parser.core.preprocessor import Preprocessor

        # Get bbox from region
        bbox_data = region.get("bbox")
        if not bbox_data:
            return None

        # Create BoundingBox from dict or list (VL returns list format)
        if isinstance(bbox_data, list) and len(bbox_data) == 4:
            # VL classifier returns [x0_norm, y0_norm, x1_norm, y1_norm]
            # But we need page dimensions - get them from the page
            from deep_parser.core.preprocessor import Preprocessor
            prep = Preprocessor()
            page_width, page_height = prep.get_page_dimensions(page)
            from deep_parser.utils.bbox import create_bbox_from_normalized
            x0_norm, y0_norm, x1_norm, y1_norm = bbox_data
            bbox = create_bbox_from_normalized(
                x0_norm, y0_norm, x1_norm, y1_norm,
                page_width, page_height
            )
        elif isinstance(bbox_data, dict):
            bbox = BoundingBox(**bbox_data)
        else:
            bbox = bbox_data

        # Extract image using preprocessor
        # Prefer crop_region_from_image if page_image is provided (avoids re-rendering)
        preprocessor = Preprocessor()
        if page_image is not None and img_width is not None and img_height is not None:
            image_bytes = preprocessor.crop_region_from_image(
                page_image, bbox, img_width, img_height
            )
        else:
            image_bytes = preprocessor.crop_region(page, bbox)

        # Classify image type and generate description
        description = self._describe_image(image_bytes)

        # Save image
        file_path = self._save_image(
            image_bytes, doc_name, page_number, index
        )

        return ImageData(
            image_type=ImageType(region.get("type", "photo")),
            bounding_box=bbox,
            caption=description.get("caption_text") if description else None,
            semantic_description=description.get("description") if description else None,
            file_path=str(file_path),
            has_caption=region.get("has_caption", False),
        )

    def _describe_image(self, image_bytes: bytes) -> Optional[dict]:
        """
        Generate description and classify image using VL model.

        Args:
            image_bytes: Image data

        Returns:
            Dict with image_type, description, has_caption, text_content
        """
        try:
            prompt = get_image_description_prompt()
            result = self.qwen_client.complete(
                prompt=prompt,
                image=image_bytes,
                response_format="json",
            )
            return result
        except Exception as e:
            logger.warning(f"Failed to describe image: {e}")
            return None

    async def _adescribe_image(self, image_bytes: bytes) -> Optional[dict]:
        """
        Async version of _describe_image.

        Args:
            image_bytes: Image data

        Returns:
            Dict with image_type, description, has_caption, text_content
        """
        try:
            prompt = get_image_description_prompt()
            result = await self.qwen_client.acomplete(
                prompt=prompt,
                image=image_bytes,
                response_format="json",
            )
            return result
        except Exception as e:
            logger.warning(f"Failed to describe image (async): {e}")
            return None

    def _save_image(
        self,
        image_bytes: bytes,
        doc_name: str,
        page_number: int,
        index: int,
    ) -> Path:
        """
        Save image to disk.

        Args:
            image_bytes: Image data
            doc_name: Document name
            page_number: Page number
            index: Image index on page

        Returns:
            Path to saved image
        """
        # Create doc-specific directory
        doc_dir = self.output_dir / self._sanitize_name(doc_name)
        doc_dir.mkdir(parents=True, exist_ok=True)

        # Generate filename
        filename = f"page_{page_number:04d}_image_{index:02d}.png"
        file_path = doc_dir / filename

        # Save image
        with open(file_path, "wb") as f:
            f.write(image_bytes)

        logger.debug(f"Saved image: {file_path}")
        return file_path

    def _sanitize_name(self, name: str) -> str:
        """Sanitize document name for directory creation"""
        # Remove invalid characters
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            name = name.replace(char, "_")
        # Remove leading/trailing dots and spaces
        name = name.strip(". ")
        return name or "document"

    def classify_chart_type(self, image_bytes: bytes) -> Optional[dict]:
        """
        Specifically classify chart types.

        Returns detailed info for charts:
        - Chart type (bar, line, pie, scatter, etc.)
        - Axes labels
        - Data series info
        """
        prompt = """Analyze this chart in detail.

Identify:
1. Chart type (bar, line, pie, scatter, area, radar, box, histogram, etc.)
2. X-axis label and units
3. Y-axis label and units
4. Data series (how many, what they represent)
5. Key insights (trends, patterns, outliers)

Return JSON:
{
  "chart_type": "bar|line|pie|scatter|area|...",
  "x_axis": {"label": "...", "units": "..."},
  "y_axis": {"label": "...", "units": "..."},
  "series": [
    {"name": "...", "color": "...", "data_points": N}
  ],
  "insights": ["trend1", "trend2"],
  "title": "chart title if visible"
}
"""

        try:
            result = self.qwen_client.complete(
                prompt=prompt,
                image=image_bytes,
                response_format="json",
            )
            return result
        except Exception as e:
            logger.warning(f"Failed to classify chart: {e}")
            return None

    def extract_text_from_image(self, image_bytes: bytes) -> Optional[str]:
        """
        Extract any visible text from an image.

        Useful for charts with labels, diagrams with annotations, etc.
        """
        prompt = """Extract ALL visible text from this image.

Include:
- Labels
- Titles
- Legends
- Annotations
- Axis labels

Return JSON:
{
  "text_content": ["text1", "text2", ...],
  "has_text": true,
  "primary_text": "main text if any"
}
"""

        try:
            result = self.qwen_client.complete(
                prompt=prompt,
                image=image_bytes,
                response_format="json",
            )
            return result
        except Exception as e:
            logger.warning(f"Failed to extract text from image: {e}")
            return None

    def detect_captions_in_page(
        self,
        page,
        image_bboxes: list[BoundingBox],
    ) -> dict[str, str]:
        """
        Detect captions near images on the page.

        Captions are typically:
- Below images (figures)
- Above images (tables)
- Small font size
- Centered relative to image

        Returns:
            Dict mapping image index to caption text
        """
        captions = {}

        # Extract text blocks from page
        text_blocks = page.get_text("dict")["blocks"]

        for img_idx, img_bbox in enumerate(image_bboxes):
            # Look for text near the image
            for block in text_blocks:
                if block["type"] != 0:  # 0 is text
                    continue

                block_bbox = block["bbox"]  # (x0, y0, x1, y1)

                # Check if text is below image (caption)
                if (
                    abs(block_bbox[0] - img_bbox.x0_pdf) < 50  # Similar x position
                    and block_bbox[1] > img_bbox.y1_pdf  # Below image
                    and block_bbox[1] < img_bbox.y1_pdf + 100  # Within 100 points
                ):
                    text = "".join([line["text"] for line in block["lines"]])
                    captions[str(img_idx)] = text
                    break

        return captions

    def get_image_summary(self, image_data: ImageData) -> str:
        """
        Generate a human-readable summary of an image for RAG.

        Args:
            image_data: Image data object

        Returns:
            Summary string
        """
        if image_data.semantic_description:
            return image_data.semantic_description

        parts = [f"{image_data.image_type.value}"]

        if image_data.caption:
            parts.append(f'"{image_data.caption}"')

        return " ".join(parts)

    def batch_extract_images(
        self,
        pages: list,
        classifications: list,
        doc_name: str,
    ) -> dict[int, list[ImageData]]:
        """
        Extract images from multiple pages.

        Args:
            pages: List of page objects
            classifications: List of page classifications
            doc_name: Document name

        Returns:
            Dict mapping page number to list of images
        """
        all_images = {}

        for page_num, (page, classification) in enumerate(zip(pages, classifications), 1):
            try:
                images = self.extract_images(page, classification, doc_name, page_num)
                if images:
                    all_images[page_num] = images
            except Exception as e:
                logger.error(f"Failed to extract images from page {page_num}: {e}")

        return all_images
