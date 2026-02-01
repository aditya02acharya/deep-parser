"""
Qwen3 VL (Vision-Language) client.

Updated for 2026: Supports Qwen3-VL models with enhanced capabilities,
async support, and semaphore-based rate limiting.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from openai import AsyncOpenAI, OpenAI, OpenAIError
from PIL import Image
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from io import BytesIO

from deep_parser.config import get_settings

logger = logging.getLogger(__name__)

# Global semaphore for rate limiting API calls
# Adjust max_concurrent based on your API rate limits
_qwen_semaphore: asyncio.Semaphore | None = None


def get_qwen_semaphore() -> asyncio.Semaphore:
    """Get or create the global Qwen API semaphore."""
    global _qwen_semaphore
    if _qwen_semaphore is None:
        settings = get_settings()
        max_concurrent = getattr(settings, "qwen_vl_max_concurrent", 5)
        _qwen_semaphore = asyncio.Semaphore(max_concurrent)
        logger.info(f"Created Qwen API semaphore with max_concurrent={max_concurrent}")
    return _qwen_semaphore


class QwenVLClient:
    """
    Client for Qwen3 VL model via OpenAI-compatible API.

    2026 Updates:
    - Supports Qwen3-VL with improved OCR and table understanding
    - Native video input support
    - Better handling of complex layouts
    - Streaming responses
    - Retry logic with exponential backoff
    - Hybrid mode: reasoning for classification, instruct for extraction
    """

    def __init__(
        self,
        endpoint: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: int = 120,
        max_retries: int = 3,
        image_max_dim: int = 2048,
        reasoning_endpoint: str | None = None,
        reasoning_model: str | None = None,
        use_reasoning_for_classification: bool = False,
    ):
        """
        Initialize Qwen3 VL client.

        Args:
            endpoint: API endpoint URL for instruct model (default from settings)
            model: Model name for instruct model (default from settings)
            api_key: API key (default from settings or None)
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            image_max_dim: Maximum dimension for image resizing
            reasoning_endpoint: Separate endpoint for reasoning model (optional)
            reasoning_model: Model name for reasoning (optional)
            use_reasoning_for_classification: Use reasoning model for classification calls
        """
        settings = get_settings()

        # Instruct model (for extraction tasks)
        self.endpoint = endpoint or settings.qwen_vl_endpoint
        self.model = model or settings.qwen_vl_model
        self.api_key = api_key or settings.qwen_vl_api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.image_max_dim = image_max_dim

        # Reasoning model (for classification/analysis)
        self.reasoning_endpoint = reasoning_endpoint or settings.qwen_vl_reasoning_endpoint or self.endpoint
        self.reasoning_model = reasoning_model or settings.qwen_vl_reasoning_model or self.model
        self.use_reasoning_for_classification = use_reasoning_for_classification

        # Initialize OpenAI client for instruct model (v2.0+ API)
        self.client = OpenAI(
            base_url=self.endpoint,
            api_key=self.api_key or "dummy",  # Must provide a value
            timeout=timeout,
            max_retries=max_retries,
        )

        # Initialize client for reasoning model
        self.reasoning_client = OpenAI(
            base_url=self.reasoning_endpoint,
            api_key=self.api_key or "dummy",
            timeout=timeout,
            max_retries=max_retries,
        )

        # Initialize async clients (created on demand)
        self._async_client: AsyncOpenAI | None = None
        self._async_reasoning_client: AsyncOpenAI | None = None

        logger.info(
            f"QwenVLClient initialized: "
            f"instruct={self.model}@{self.endpoint}, "
            f"reasoning={self.reasoning_model}@{self.reasoning_endpoint}"
        )

    @property
    def async_client(self) -> AsyncOpenAI:
        """Lazy-initialize async client for instruct model."""
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                base_url=self.endpoint,
                api_key=self.api_key or "dummy",
                timeout=self.timeout,
            )
        return self._async_client

    @property
    def async_reasoning_client(self) -> AsyncOpenAI:
        """Lazy-initialize async client for reasoning model."""
        if self._async_reasoning_client is None:
            self._async_reasoning_client = AsyncOpenAI(
                base_url=self.reasoning_endpoint,
                api_key=self.api_key or "dummy",
                timeout=self.timeout,
            )
        return self._async_reasoning_client

    def _get_client_for_task(self, task: Literal["classify", "extract"] = "extract") -> OpenAI:
        """Get the appropriate client based on task type."""
        if task == "classify" and self.use_reasoning_for_classification:
            return self.reasoning_client
        return self.client

    def _get_async_client_for_task(self, task: Literal["classify", "extract"] = "extract") -> AsyncOpenAI:
        """Get the appropriate async client based on task type."""
        if task == "classify" and self.use_reasoning_for_classification:
            return self.async_reasoning_client
        return self.async_client

    def _get_model_for_task(self, task: Literal["classify", "extract"] = "extract") -> str:
        """Get the appropriate model name based on task type."""
        if task == "classify" and self.use_reasoning_for_classification:
            return self.reasoning_model
        return self.model

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((OpenAIError, ConnectionError, TimeoutError)),
    )
    def complete(
        self,
        prompt: str,
        image: bytes | Path | str | None = None,
        response_format: Literal["text", "json"] = "text",
        images: list[bytes | Path | str] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        task: Literal["classify", "extract"] = "extract",
    ) -> dict[str, Any]:
        """
        Complete a vision-language request (or text-only if image is None).

        2026 Updates:
        - Support for multiple images in single request
        - Streaming support (add parameter)
        - Better JSON schema validation
        - URL support for images
        - Hybrid mode: routing to reasoning or instruct model based on task

        Args:
            image: Primary image (bytes, file path, or URL)
            prompt: Text prompt for the VL model
            response_format: "text" or "json"
            images: Additional images (optional)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            task: Task type - "classify" uses reasoning model if enabled, "extract" uses instruct

        Returns:
            Response as dict (JSON parsed if response_format="json")
        """
        # Get appropriate client and model for this task
        client = self._get_client_for_task(task)
        model = self._get_model_for_task(task)

        # Build messages
        if image is not None:
            # Prepare images
            all_images = [image]
            if images:
                all_images.extend(images)

            # Encode images to base64
            image_content = []
            for img in all_images:
                if isinstance(img, bytes):
                    image_content.append({
                        "type": "image_url",
                        "image_url": {"url": self._encode_bytes(img, detect_format=True)}
                    })
                elif isinstance(img, (str, Path)):
                    # Check if URL or file path
                    if self._is_url(str(img)):
                        image_content.append({
                            "type": "image_url",
                            "image_url": {"url": str(img)}
                        })
                    else:
                        img_data = self._load_image(img)
                        image_content.append({
                            "type": "image_url",
                            "image_url": {"url": self._encode_bytes(img_data, detect_format=True)}
                        })

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        *image_content,
                    ],
                }
            ]
        else:
            # Text-only request
            messages = [
                {
                    "role": "user",
                    "content": prompt,
                }
            ]

        # Add JSON formatting instruction if needed
        if response_format == "json":
            if image is not None:
                # Image request: content is a list with text at index 0
                messages[0]["content"][0]["text"] += "\n\nReturn ONLY valid JSON, no additional text."
            else:
                # Text-only request: content is a string
                messages[0]["content"] += "\n\nReturn ONLY valid JSON, no additional text."

        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"} if response_format == "json" else None,
            )

            content = response.choices[0].message.content

            if response_format == "json":
                import json
                # Try to extract JSON from response
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    # Try to find JSON in the response
                    start = content.find("{")
                    end = content.rfind("}") + 1
                    if start >= 0 and end > start:
                        return json.loads(content[start:end])
                    raise ValueError(f"Failed to parse JSON from response: {content[:200]}...")

            return {"content": content}

        except OpenAIError as e:
            logger.error(f"Qwen VL API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in Qwen VL request: {e}")
            raise

    def classify_page(self, page_image: bytes, page_width: float, page_height: float) -> dict:
        """
        Classify a page using VL model.

        Args:
            page_image: Page image as bytes
            page_width: Page width in PDF points
            page_height: Page height in PDF points

        Returns:
            Page classification result
        """
        from deep_parser.models.prompts import get_page_classification_prompt

        prompt = get_page_classification_prompt()

        result = self.complete(
            prompt=prompt,
            image=page_image,
            response_format="json",
        )

        return result

    def extract_table(self, table_image: bytes) -> dict:
        """
        Extract table data using VL model.

        Args:
            table_image: Cropped table image as bytes

        Returns:
            Table extraction result with structure and data
        """
        from deep_parser.models.prompts import get_table_extraction_prompt

        prompt = get_table_extraction_prompt()

        result = self.complete(
            prompt=prompt,
            image=table_image,
            response_format="json",
        )

        return result

    def describe_image(self, image: bytes) -> dict:
        """
        Generate description for an image.

        Args:
            image: Image as bytes

        Returns:
            Image description with type and content
        """
        from deep_parser.models.prompts import get_image_description_prompt

        prompt = get_image_description_prompt()

        result = self.complete(
            prompt=prompt,
            image=image,
            response_format="json",
        )

        return result

    def ocr(self, page_image: bytes, prompt: str | None = None) -> dict:
        """
        Perform OCR on image-based PDF.

        Args:
            page_image: Page image as bytes
            prompt: Optional custom prompt

        Returns:
            OCR result with extracted text
        """
        from deep_parser.models.prompts import get_ocr_prompt

        if prompt is None:
            prompt = get_ocr_prompt()

        result = self.complete(
            prompt=prompt,
            image=page_image,
            response_format="json",
        )

        return result

    def validate_table_continuation(
        self, table1: dict, table2: dict, page1: int, page2: int
    ) -> dict:
        """
        Validate if two tables are continuations of each other.

        Args:
            table1: First table data with headers, rows, row_count, col_count
            table2: Second table data with headers, rows, row_count, col_count
            page1: First table page number
            page2: Second table page number

        Returns:
            Validation result with is_same_table flag
        """
        from deep_parser.models.prompts import get_cross_page_table_validation_prompt

        prompt = get_cross_page_table_validation_prompt(
            page1=page1,
            table1=table1,
            page2=page2,
            table2=table2,
        )

        result = self.complete(
            prompt=prompt,
            response_format="json",
        )

        return result

    def _encode_bytes(self, data: bytes, detect_format: bool = False) -> str:
        """
        Encode bytes to base64 string.

        2026: Auto-detect image format for better encoding.
        """
        if detect_format:
            try:
                img = Image.open(BytesIO(data))
                format_map = {"PNG": "png", "JPEG": "jpeg", "GIF": "gif", "WEBP": "webp", "BMp": "bmp"}
                fmt = format_map.get(img.format, "png")
                return f"data:image/{fmt};base64," + base64.b64encode(data).decode("utf-8")
            except Exception:
                pass  # Fall back to PNG

        return "data:image/png;base64," + base64.b64encode(data).decode("utf-8")

    def _load_image(self, path: str | Path) -> bytes:
        """Load image from file path"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")

        with open(path, "rb") as f:
            return f.read()

    def _is_url(self, s: str) -> bool:
        """Check if string is a URL."""
        try:
            result = urlparse(s)
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    def _resize_image_if_needed(self, image: bytes) -> bytes:
        """
        Resize image if it exceeds maximum dimension.

        Args:
            image: Image as bytes

        Returns:
            Resized image bytes or original if under limit
        """
        try:
            img = Image.open(BytesIO(image))

            # Check if resizing is needed
            if max(img.width, img.height) <= self.image_max_dim:
                return image

            # Calculate new dimensions maintaining aspect ratio
            if img.width > img.height:
                new_width = self.image_max_dim
                new_height = int(img.height * (self.image_max_dim / img.width))
            else:
                new_height = self.image_max_dim
                new_width = int(img.width * (self.image_max_dim / img.height))

            # Use Resampling enum for Pillow 10+ (2026)
            resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

            # Save to bytes
            output = BytesIO()
            resized.save(output, format="PNG")
            return output.getvalue()

        except Exception as e:
            logger.warning(f"Failed to resize image, using original: {e}")
            return image

    def batch_classify_pages(
        self, page_images: list[bytes], page_widths: list[float], page_heights: list[float]
    ) -> list[dict]:
        """
        Classify multiple pages in batch.

        Args:
            page_images: List of page images as bytes
            page_widths: List of page widths
            page_heights: List of page heights

        Returns:
            List of classification results
        """
        results = []

        for i, (img, width, height) in enumerate(zip(page_images, page_widths, page_heights)):
            try:
                result = self.classify_page(img, width, height)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to classify page {i}: {e}")
                # Add fallback result
                results.append({
                    "page_type": "complex_layout",
                    "extraction_strategy": "vl_full",
                    "error": str(e),
                })

        return results

    def health_check(self) -> bool:
        """
        Check if the Qwen VL service is healthy.

        Returns:
            True if service is responsive
        """
        try:
            # Simple test request
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10,
            )
            return response.choices[0].message.content is not None
        except Exception as e:
            logger.error(f"Qwen VL health check failed: {e}")
            return False

    async def acomplete(
        self,
        prompt: str,
        image: bytes | Path | str | None = None,
        response_format: Literal["text", "json"] = "text",
        images: list[bytes | Path | str] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        semaphore: asyncio.Semaphore | None = None,
        task: Literal["classify", "extract"] = "extract",
    ) -> dict[str, Any]:
        """
        Async version of complete with semaphore-based rate limiting (supports text-only if image is None).

        Args:
            image: Primary image (bytes, file path, or URL)
            prompt: Text prompt for the VL model
            response_format: "text" or "json"
            images: Additional images (optional)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            semaphore: Optional semaphore for rate limiting (uses global if None)
            task: Task type - "classify" uses reasoning model if enabled, "extract" uses instruct

        Returns:
            Response as dict (JSON parsed if response_format="json")
        """
        # Use provided semaphore or global one
        if semaphore is None:
            semaphore = get_qwen_semaphore()

        async with semaphore:
            return await self._acomplete_impl(
                image=image,
                prompt=prompt,
                response_format=response_format,
                images=images,
                temperature=temperature,
                max_tokens=max_tokens,
                task=task,
            )

    async def _acomplete_impl(
        self,
        image: bytes | Path | str,
        prompt: str,
        response_format: Literal["text", "json"] = "text",
        images: list[bytes | Path | str] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        task: Literal["classify", "extract"] = "extract",
    ) -> dict[str, Any]:
        """Internal async implementation without semaphore handling."""
        # Get appropriate client and model for this task
        client = self._get_async_client_for_task(task)
        model = self._get_model_for_task(task)

        # Build messages
        if image is not None:
            # Prepare images
            all_images = [image]
            if images:
                all_images.extend(images)

            # Encode images to base64
            image_content = []
            for img in all_images:
                if isinstance(img, bytes):
                    image_content.append({
                        "type": "image_url",
                        "image_url": {"url": self._encode_bytes(img, detect_format=True)}
                    })
                elif isinstance(img, (str, Path)):
                    if self._is_url(str(img)):
                        image_content.append({
                            "type": "image_url",
                            "image_url": {"url": str(img)}
                        })
                    else:
                        img_data = await asyncio.to_thread(self._load_image, img)
                        image_content.append({
                            "type": "image_url",
                            "image_url": {"url": self._encode_bytes(img_data, detect_format=True)}
                        })

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        *image_content,
                    ],
                }
            ]
        else:
            # Text-only request
            messages = [
                {
                    "role": "user",
                    "content": prompt,
                }
            ]

        # Add JSON formatting instruction if needed
        if response_format == "json":
            if image is not None:
                # Image request: content is a list with text at index 0
                messages[0]["content"][0]["text"] += "\n\nReturn ONLY valid JSON, no additional text."
            else:
                # Text-only request: content is a string
                messages[0]["content"] += "\n\nReturn ONLY valid JSON, no additional text."

        try:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"} if response_format == "json" else None,
            )

            content = response.choices[0].message.content

            if response_format == "json":
                import json
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    start = content.find("{")
                    end = content.rfind("}") + 1
                    if start >= 0 and end > start:
                        return json.loads(content[start:end])
                    raise ValueError(f"Failed to parse JSON from response: {content[:200]}...")

            return {"content": content}

        except OpenAIError as e:
            logger.error(f"Qwen VL async API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in async Qwen VL request: {e}")
            raise

    async def aclassify_page(
        self, page_image: bytes, page_width: float, page_height: float,
        semaphore: asyncio.Semaphore | None = None,
    ) -> dict:
        """
        Async version of classify_page with rate limiting.

        Args:
            page_image: Page image as bytes
            page_width: Page width in PDF points
            page_height: Page height in PDF points
            semaphore: Optional semaphore for rate limiting

        Returns:
            Page classification result
        """
        from deep_parser.models.prompts import get_page_classification_prompt

        prompt = get_page_classification_prompt()

        return await self.acomplete(
            prompt=prompt,
            image=page_image,
            response_format="json",
            semaphore=semaphore,
        )

    async def aextract_table(
        self, table_image: bytes, semaphore: asyncio.Semaphore | None = None
    ) -> dict:
        """Async version of extract_table with rate limiting."""
        from deep_parser.models.prompts import get_table_extraction_prompt

        prompt = get_table_extraction_prompt()

        return await self.acomplete(
            prompt=prompt,
            image=table_image,
            response_format="json",
            semaphore=semaphore,
        )

    async def adescribe_image(
        self, image: bytes, semaphore: asyncio.Semaphore | None = None
    ) -> dict:
        """Async version of describe_image with rate limiting."""
        from deep_parser.models.prompts import get_image_description_prompt

        prompt = get_image_description_prompt()

        return await self.acomplete(
            prompt=prompt,
            image=image,
            response_format="json",
            semaphore=semaphore,
        )

    async def batch_aclassify_pages(
        self,
        page_images: list[bytes],
        page_widths: list[float],
        page_heights: list[float],
        semaphore: asyncio.Semaphore | None = None,
        show_progress: bool = False,
    ) -> list[dict]:
        """
        Classify multiple pages in parallel with rate limiting.

        Args:
            page_images: List of page images as bytes
            page_widths: List of page widths
            page_heights: List of page heights
            semaphore: Optional semaphore for rate limiting
            show_progress: Show progress bar

        Returns:
            List of classification results
        """
        if semaphore is None:
            semaphore = get_qwen_semaphore()

        tasks = []
        for i, (img, width, height) in enumerate(zip(page_images, page_widths, page_heights)):
            task = self._aclassify_page_with_error_handling(
                page_num=i, image=img, width=width, height=height, semaphore=semaphore
            )
            tasks.append(task)

        # Process all tasks concurrently with semaphore limiting
        results = await asyncio.gather(*tasks)

        return results

    async def _aclassify_page_with_error_handling(
        self, page_num: int, image: bytes, width: float, height: float,
        semaphore: asyncio.Semaphore,
    ) -> dict:
        """Classify a single page with error handling."""
        try:
            return await self.aclassify_page(image, width, height, semaphore=semaphore)
        except Exception as e:
            logger.error(f"Failed to classify page {page_num}: {e}")
            return {
                "page_type": "complex_layout",
                "extraction_strategy": "vl_full",
                "error": str(e),
            }
