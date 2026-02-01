"""
Document preprocessor for rendering and format conversion.

Handles:
- Page rendering to images
- Image cropping for VL extraction
- Format conversions
"""

import io
import logging
from pathlib import Path
from typing import Literal, Tuple

from PIL import Image
from deep_parser.models.schema import BoundingBox
from deep_parser.utils.bbox import expand_bbox

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    Preprocess document pages for VL model input.

    - Render pages to images
    - Crop regions for targeted extraction
    - Handle image format conversions
    """

    def __init__(
        self,
        image_format: Literal["png", "jpeg"] = "png",
        dpi: int = 150,
        max_image_dim: int = 2048,
    ):
        """
        Initialize preprocessor.

        Args:
            image_format: Output image format ("png" or "jpeg")
            dpi: DPI for rendering (higher = better quality, larger images)
            max_image_dim: Maximum dimension for resizing
        """
        self.image_format = image_format
        self.dpi = dpi
        self.max_image_dim = max_image_dim

    def render_page_as_image(
        self,
        page,
        image_format: Literal["png", "jpeg"] | None = None,
    ) -> bytes:
        """
        Render a page to an image for VL model input.

        Args:
            page: PyMuPDF page object
            image_format: Override image format for this render

        Returns:
            Image bytes
        """
        fmt = image_format or self.image_format

        # Get page dimensions
        rect = page.rect
        width = int(rect.width)
        height = int(rect.height)

        # Calculate zoom based on DPI
        # PyMuPDF default is 72 DPI, so zoom = dpi / 72
        zoom = self.dpi / 72

        # Render page to pixmap
        import fitz
        mat = fitz.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=mat)

        # Convert to PIL Image
        img_bytes = pixmap.tobytes(fmt)
        pil_image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples_rgb)

        # Resize if needed
        if max(pil_image.width, pil_image.height) > self.max_image_dim:
            pil_image = self._resize_image(pil_image)

        # Convert to bytes
        output = io.BytesIO()
        pil_image.save(output, format=fmt.upper())
        return output.getvalue()

    def render_page_to_file(
        self,
        page,
        output_path: str | Path,
        image_format: Literal["png", "jpeg"] | None = None,
    ) -> Path:
        """
        Render a page and save to file.

        Args:
            page: PyMuPDF page object
            output_path: Output file path
            image_format: Override image format

        Returns:
            Path to saved image
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        image_bytes = self.render_page_as_image(page, image_format)

        with open(output_path, "wb") as f:
            f.write(image_bytes)

        return output_path

    def crop_region(
        self,
        page,
        bbox: BoundingBox,
        expand_percent: float = 0.05,
    ) -> bytes:
        """
        Crop a specific region from a page.

        Useful for extracting tables or images for targeted VL processing.

        Args:
            page: PyMuPDF page object
            bbox: Bounding box of region to crop
            expand_percent: Percentage to expand bbox (padding)

        Returns:
            Cropped region as image bytes
        """
        # Expand bbox slightly for context
        expanded_bbox = expand_bbox(bbox, expand_percent=expand_percent)

        # Get clip rectangle for PyMuPDF
        clip_rect = expanded_bbox.to_extraction_bbox()

        # Render just the region
        zoom = self.dpi / 72
        import fitz
        mat = fitz.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=mat, clip=clip_rect)

        # Convert to PIL Image
        fmt = self.image_format.upper()
        pil_image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples_rgb)

        # Convert to bytes
        output = io.BytesIO()
        pil_image.save(output, format=fmt)
        return output.getvalue()

    def crop_region_from_image(
        self,
        image_bytes: bytes,
        bbox: BoundingBox,
        image_width: int,
        image_height: int,
    ) -> bytes:
        """
        Crop a region from an already-rendered image.

        Args:
            image_bytes: Source image bytes
            bbox: Bounding box (normalized coordinates)
            image_width: Image width in pixels
            image_height: Image height in pixels

        Returns:
            Cropped region as image bytes
        """
        # Convert normalized bbox to pixel coordinates
        x0 = int(bbox.x0_norm * image_width)
        y0 = int(bbox.y0_norm * image_height)
        x1 = int(bbox.x1_norm * image_width)
        y1 = int(bbox.y1_norm * image_height)

        # Load image
        pil_image = Image.open(io.BytesIO(image_bytes))

        # Crop
        cropped = pil_image.crop((x0, y0, x1, y1))

        # Convert to bytes
        output = io.BytesIO()
        cropped.save(output, format=self.image_format.upper())
        return output.getvalue()

    def _resize_image(self, image: Image.Image) -> Image.Image:
        """Resize image to max dimension while maintaining aspect ratio"""
        width, height = image.size

        if width > height:
            new_width = self.max_image_dim
            new_height = int(height * (self.max_image_dim / width))
        else:
            new_height = self.max_image_dim
            new_width = int(width * (self.max_image_dim / height))

        return image.resize((new_width, new_height), Image.LANCZOS)

    def convert_image_format(
        self,
        image_bytes: bytes,
        from_format: Literal["png", "jpeg", "webp"],
        to_format: Literal["png", "jpeg", "webp"],
    ) -> bytes:
        """
        Convert image between formats.

        Args:
            image_bytes: Source image bytes
            from_format: Source format
            to_format: Target format

        Returns:
            Converted image bytes
        """
        pil_image = Image.open(io.BytesIO(image_bytes))

        # Handle RGBA for JPEG (convert to RGB)
        if to_format == "jpeg" and pil_image.mode in ("RGBA", "LA", "P"):
            # Create white background
            background = Image.new("RGB", pil_image.size, (255, 255, 255))
            if pil_image.mode == "P":
                pil_image = pil_image.convert("RGBA")
            background.paste(pil_image, mask=pil_image.split()[-1] if pil_image.mode == "RGBA" else None)
            pil_image = background

        output = io.BytesIO()
        pil_image.save(output, format=to_format.upper())
        return output.getvalue()

    def get_page_dimensions(self, page) -> Tuple[float, float]:
        """
        Get page dimensions in PDF points.

        Args:
            page: PyMuPDF page object

        Returns:
            Tuple of (width, height) in PDF points
        """
        rect = page.rect
        return (rect.width, rect.height)

    def get_page_rotation(self, page) -> int:
        """
        Get page rotation angle.

        Args:
            page: PyMuPDF page object

        Returns:
            Rotation angle (0, 90, 180, 270)
        """
        return page.rotation

    def check_if_blank(self, page) -> bool:
        """
        Check if a page is blank (empty).

        Args:
            page: PyMuPDF page object

        Returns:
            True if page appears blank
        """
        # Check text content
        text = page.get_text("text").strip()
        if text:
            return False

        # Check images
        image_list = page.get_images()
        if image_list:
            return False

        # Check drawings
        drawing_list = page.get_drawings()
        if drawing_list:
            return False

        return True

    def extract_embedded_images(self, page) -> list[dict]:
        """
        Extract embedded images from a page.

        Args:
            page: PyMuPDF page object

        Returns:
            List of dicts with image data and bbox
        """
        image_list = page.get_images()
        images = []

        for img_index, img in enumerate(image_list):
            try:
                # Get image reference
                xref = img[0]

                # Extract image
                base_image = page.parent.extract_image(xref)
                image_bytes = base_image["image"]
                image_format = base_image.get("ext", "png")

                # Get image bbox (approximate position)
                # This is a simplification - you'd need to find where the image is placed
                img_rects = page.get_image_rects(xref)
                if img_rects:
                    rect = img_rects[0]
                    images.append({
                        "index": img_index,
                        "xref": xref,
                        "bytes": image_bytes,
                        "format": image_format,
                        "bbox": (rect.x0, rect.y0, rect.x1, rect.y1),
                    })

            except Exception as e:
                logger.warning(f"Failed to extract image {img_index}: {e}")

        return images

    def render_multiple_pages(
        self,
        pages,
        output_dir: str | Path,
        prefix: str = "page",
    ) -> list[Path]:
        """
        Render multiple pages to files.

        Args:
            pages: Iterable of page objects
            output_dir: Output directory
            prefix: File name prefix

        Returns:
            List of paths to rendered images
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = []
        for i, page in enumerate(pages, 1):
            ext = f".{self.image_format}"
            filename = f"{prefix}_{i:04d}{ext}"
            output_path = output_dir / filename

            path = self.render_page_to_file(page, output_path)
            paths.append(path)

        return paths
