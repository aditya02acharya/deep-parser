"""
VL-first page classifier.

This is the CRITICAL first step in the extraction pipeline.
Every page is classified by the VL model before any extraction begins.
The classification determines the extraction strategy.

2026: Added thinking-based classification for Qwen3 VL Reasoning with higher accuracy.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Literal

from deep_parser.llm.qwen_client import QwenVLClient
from deep_parser.models.prompts import (
    get_page_classification_prompt,
    get_thinking_page_classification_prompt,
    get_multistage_classification_prompt,
)
from deep_parser.models.schema import (
    Artifact,
    BoundingBox,
    Column,
    ContentType,
    ExtractionStrategy,
    ImageType,
    LayoutComplexity,
    PageClassification,
    PageType,
    ReadingOrderItem,
)

logger = logging.getLogger(__name__)


class PageClassifier:
    """
    VL-based page classifier.

    This runs FIRST on every page before any extraction.
    The classification result determines:
    - What content types are present
    - How complex the layout is
    - What extraction strategy to use
    - Where tables and images are located
    - The correct reading order for content
    """

    def __init__(self, qwen_client: QwenVLClient):
        """
        Initialize the page classifier.

        Args:
            qwen_client: Qwen VL client for vision-based classification
        """
        self.qwen_client = qwen_client

    def classify(
        self,
        page_image: bytes,
        page_width: float,
        page_height: float,
        page_number: int = 1,
    ) -> PageClassification:
        """
        Classify a page using the VL model.

        This is the critical first step - always run classification before extraction.

        Args:
            page_image: Page image as bytes (PNG/JPEG)
            page_width: Page width in PDF points
            page_height: Page height in PDF points
            page_number: Page number (1-indexed)

        Returns:
            PageClassification with detailed analysis
        """
        prompt = get_page_classification_prompt()

        try:
            result = self.qwen_client.complete(
                image=page_image,
                prompt=prompt,
                response_format="json",
            )

            classification = self._parse_classification_result(
                result, page_width, page_height, page_number
            )

            logger.info(
                f"Page {page_number} classified as: {classification.page_type}, "
                f"strategy: {classification.extraction_strategy}, "
                f"complexity: {classification.layout_complexity}"
            )

            return classification

        except Exception as e:
            logger.error(f"VL classification failed for page {page_number}: {e}")
            # Fall back to safe default - use VL extraction
            return self._get_fallback_classification(
                page_width, page_height, page_number
            )

    async def aclassify(
        self,
        page_image: bytes,
        page_width: float,
        page_height: float,
        page_number: int = 1,
    ) -> PageClassification:
        """
        Async version of classify with rate limiting.

        Args:
            page_image: Page image as bytes (PNG/JPEG)
            page_width: Page width in PDF points
            page_height: Page height in PDF points
            page_number: Page number (1-indexed)

        Returns:
            PageClassification with detailed analysis
        """
        prompt = get_page_classification_prompt()

        try:
            result = await self.qwen_client.acomplete(
                image=page_image,
                prompt=prompt,
                response_format="json",
            )

            classification = self._parse_classification_result(
                result, page_width, page_height, page_number
            )

            logger.info(
                f"Page {page_number} async classified as: {classification.page_type}, "
                f"strategy: {classification.extraction_strategy}, "
                f"complexity: {classification.layout_complexity}"
            )

            return classification

        except Exception as e:
            logger.error(f"Async VL classification failed for page {page_number}: {e}")
            # Fall back to safe default - use VL extraction
            return self._get_fallback_classification(
                page_width, page_height, page_number
            )

    def _parse_classification_result(
        self,
        result: dict,
        page_width: float,
        page_height: float,
        page_number: int,
    ) -> PageClassification:
        """Parse VL classification result into PageClassification model"""
        page_type_str = result.get("page_type", "simple_text")
        layout_complexity_str = result.get("layout_complexity", "simple")
        extraction_strategy_str = result.get("extraction_strategy", "vl_full")

        # Parse columns
        columns = self._parse_columns(
            result.get("column_structure", {}).get("columns", []),
            page_width,
            page_height,
        )

        # Parse reading order
        reading_order = self._parse_reading_order(
            result.get("reading_order", []),
            page_width,
            page_height,
        )

        # Parse artifacts
        artifacts = self._parse_artifacts(
            result.get("artifacts_to_exclude", []),
            page_width,
            page_height,
        )

        # Parse tables
        table_regions = result.get("tables", [])

        # Parse images
        image_regions = result.get("images", [])

        # Parse headers
        header_regions = result.get("headers", [])

        return PageClassification(
            page_type=PageType(page_type_str),
            content_types=[ContentType(ct) for ct in result.get("content_types", [])],
            layout_complexity=LayoutComplexity(layout_complexity_str),
            column_count=result.get("column_structure", {}).get("column_count", 1),
            columns=columns,
            reading_order=reading_order,
            artifacts_to_exclude=artifacts,
            table_regions=table_regions,
            image_regions=image_regions,
            header_regions=header_regions,
            is_image_based=result.get("is_image_based", False),
            extraction_strategy=ExtractionStrategy(extraction_strategy_str),
            raw_response=result,
        )

    def _parse_columns(
        self, columns_data: list[dict], page_width: float, page_height: float
    ) -> list[Column]:
        """Parse column data from VL result"""
        columns = []
        for col_data in columns_data:
            bbox_data = col_data.get("bbox", [])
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
                columns.append(Column(id=col_data.get("id", 1), bbox=bbox))
        return columns

    def _parse_reading_order(
        self, order_data: list[dict], page_width: float, page_height: float
    ) -> list[ReadingOrderItem]:
        """Parse reading order from VL result"""
        items = []
        for item_data in order_data:
            bbox_data = item_data.get("bbox", [])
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
                items.append(
                    ReadingOrderItem(
                        id=item_data.get("id", 0),
                        column_id=item_data.get("column_id", 1),
                        bbox=bbox,
                        type=ContentType(item_data.get("type", "text")),
                        preview=item_data.get("preview", ""),
                    )
                )
        return items

    def _parse_artifacts(
        self, artifacts_data: list[dict], page_width: float, page_height: float
    ) -> list[Artifact]:
        """Parse artifact data from VL result"""
        from deep_parser.models.schema import ArtifactType

        artifacts = []
        for artifact_data in artifacts_data:
            bbox_data = artifact_data.get("bbox", [])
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
                artifacts.append(
                    Artifact(
                        artifact_type=ArtifactType(artifact_data.get("type", "footer")),
                        bounding_box=bbox,
                        text=artifact_data.get("text"),
                    )
                )
        return artifacts

    def _get_fallback_classification(
        self, page_width: float, page_height: float, page_number: int
    ) -> PageClassification:
        """
        Get a safe fallback classification when VL fails.

        Defaults to VL extraction to ensure quality.
        """
        return PageClassification(
            page_type=PageType.COMPLEX_LAYOUT,
            content_types=[ContentType.TEXT],
            layout_complexity=LayoutComplexity.COMPLEX,
            column_count=1,
            columns=[
                Column(
                    id=1,
                    bbox=BoundingBox(
                        x0_pdf=0.0,
                        y0_pdf=0.0,
                        x1_pdf=page_width,
                        y1_pdf=page_height,
                        x0_norm=0.0,
                        y0_norm=0.0,
                        x1_norm=1.0,
                        y1_norm=1.0,
                        page_width=page_width,
                        page_height=page_height,
                        page_rotation=0,
                    ),
                )
            ],
            reading_order=[],
            artifacts_to_exclude=[],
            table_regions=[],
            image_regions=[],
            header_regions=[],
            is_image_based=False,
            extraction_strategy=ExtractionStrategy.VL_FULL,
            raw_response=None,
        )

    def should_use_vl_extraction(self, classification: PageClassification) -> bool:
        """
        Determine if VL extraction should be used based on classification.

        Args:
            classification: Page classification result

        Returns:
            True if VL extraction is recommended
        """
        return classification.extraction_strategy in [
            ExtractionStrategy.VL_FULL,
            ExtractionStrategy.HYBRID_TABLES,
            ExtractionStrategy.HYBRID_IMAGES,
        ]

    def should_use_vl_for_tables(self, classification: PageClassification) -> bool:
        """Check if tables should be extracted with VL"""
        return classification.extraction_strategy in [
            ExtractionStrategy.VL_FULL,
            ExtractionStrategy.HYBRID_TABLES,
        ]

    def should_use_vl_for_images(self, classification: PageClassification) -> bool:
        """Check if images should be extracted with VL"""
        return classification.extraction_strategy in [
            ExtractionStrategy.VL_FULL,
            ExtractionStrategy.HYBRID_IMAGES,
        ]

    def get_table_regions(
        self, classification: PageClassification, page_width: float, page_height: float
    ) -> list[BoundingBox]:
        """
        Get bounding boxes for all detected table regions.

        Args:
            classification: Page classification result
            page_width: Page width in PDF points
            page_height: Page height in PDF points

        Returns:
            List of bounding boxes for tables
        """
        bboxes = []
        for table_data in classification.table_regions:
            bbox_data = table_data.get("bbox", [])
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
                bboxes.append(bbox)
        return bboxes

    def get_image_regions(
        self, classification: PageClassification, page_width: float, page_height: float
    ) -> list[dict]:
        """
        Get bounding boxes and metadata for all detected image regions.

        Args:
            classification: Page classification result
            page_width: Page width in PDF points
            page_height: Page height in PDF points

        Returns:
            List of dicts with bbox, image_type, has_caption
        """
        regions = []
        for image_data in classification.image_regions:
            bbox_data = image_data.get("bbox", [])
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
                regions.append(
                    {
                        "bbox": bbox,
                        "image_type": image_data.get("type", "photo"),
                        "has_caption": image_data.get("has_caption", False),
                        "reading_order": image_data.get("reading_order", 0),
                    }
                )
        return regions

    def classify_with_thinking(
        self,
        page_image: bytes,
        page_width: float,
        page_height: float,
        page_number: int = 1,
    ) -> PageClassification:
        """
        Classify a page using Qwen3 VL Reasoning with thinking prompts.

        Uses structured delimiters to separate reasoning from output,
        enabling higher accuracy through multi-step reasoning.

        Args:
            page_image: Page image as bytes (PNG/JPEG)
            page_width: Page width in PDF points
            page_height: Page height in PDF points
            page_number: Page number (1-indexed)

        Returns:
            PageClassification with reasoning tracked
        """
        prompt = get_thinking_page_classification_prompt()

        try:
            # Use text format since we parse structured delimiters
            result = self.qwen_client.complete(
                image=page_image,
                prompt=prompt,
                response_format="text",
            )

            # Parse response with structured delimiters
            classification = self._parse_thinking_response(
                result, page_width, page_height, page_number
            )

            logger.info(
                f"Page {page_number} classified with thinking: {classification.page_type}, "
                f"strategy: {classification.extraction_strategy}, "
                f"confidence: {classification.confidence}"
            )

            # Log reasoning for debugging
            if classification.reasoning:
                logger.debug(f"Page {page_number} reasoning: {classification.reasoning[:200]}...")

            return classification

        except Exception as e:
            logger.error(f"Thinking classification failed for page {page_number}: {e}")
            # Fall back to regular classification
            return self.classify(page_image, page_width, page_height, page_number)

    def _parse_thinking_response(
        self,
        response: str,
        page_width: float,
        page_height: float,
        page_number: int,
    ) -> PageClassification:
        """Parse response with §§§ delimiters for thinking and classification"""
        # Extract classification JSON between §§§ markers
        cls_match = re.search(
            r'§§§CLASSIFICATION_START\n(.*?)\n§§§CLASSIFICATION_END',
            response, re.DOTALL
        )

        # Extract reasoning
        reason_match = re.search(
            r'§§§REASONING_START\n(.*?)\n§§§REASONING_END',
            response, re.DOTALL
        )

        if cls_match:
            try:
                # The classification is wrapped in {{ }} in the prompt
                json_str = cls_match.group(1).strip()
                # Convert double braces to single for valid JSON
                json_str = json_str.replace('{{', '{').replace('}}', '}')
                result = json.loads(json_str)

                # Add reasoning to result
                if reason_match:
                    result['reasoning'] = reason_match.group(1).strip()
                    # Extract summary from result if present
                    result['reasoning_summary'] = result.get('reasoning_summary', result['reasoning'][:200] + "...")
                else:
                    result['reasoning'] = None
                    result['reasoning_summary'] = None

                return self._parse_classification_result(
                    result, page_width, page_height, page_number
                )
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse thinking JSON: {e}, falling back")
                # Try to extract JSON from anywhere in response
                return self._parse_classification_result_safe(
                    response, page_width, page_height, page_number
                )

        # Fallback: try to find JSON anywhere in response
        return self._parse_classification_result_safe(
            response, page_width, page_height, page_number
        )

    def _parse_classification_result_safe(
        self,
        response: str,
        page_width: float,
        page_height: float,
        page_number: int,
    ) -> PageClassification:
        """Parse classification from response, handling various formats"""
        # Try to find JSON-like structure
        json_match = re.search(r'\{[^{}]*"page_type"[^{}]*\}', response, re.DOTALL)
        if json_match:
            try:
                result = json.loads(json_match.group(0))
                return self._parse_classification_result(
                    result, page_width, page_height, page_number
                )
            except json.JSONDecodeError:
                pass

        # Ultimate fallback
        return self._get_fallback_classification(page_width, page_height, page_number)

    async def aclassify_with_thinking(
        self,
        page_image: bytes,
        page_width: float,
        page_height: float,
        page_number: int = 1,
    ) -> PageClassification:
        """Async version of classify_with_thinking"""
        prompt = get_thinking_page_classification_prompt()

        try:
            result = await self.qwen_client.acomplete(
                image=page_image,
                prompt=prompt,
                response_format="text",
            )

            classification = self._parse_thinking_response(
                result, page_width, page_height, page_number
            )

            logger.info(
                f"Page {page_number} async classified with thinking: {classification.page_type}, "
                f"confidence: {classification.confidence}"
            )

            return classification

        except Exception as e:
            logger.error(f"Async thinking classification failed for page {page_number}: {e}")
            return await self.aclassify(page_image, page_width, page_height, page_number)

    def classify_multistage(
        self,
        page_image: bytes,
        page_width: float,
        page_height: float,
        page_number: int = 1,
    ) -> PageClassification:
        """
        Multi-stage classification for higher accuracy.

        Stage 1: Quick assessment
        Stage 2: Detailed analysis with classification

        This approach yields higher accuracy by separating quick assessment
        from detailed structural analysis.
        """
        prompt = get_multistage_classification_prompt()

        try:
            result = self.qwen_client.complete(
                image=page_image,
                prompt=prompt,
                response_format="text",
            )

            # Parse the multi-stage response
            return self._parse_multistage_response(
                result, page_width, page_height, page_number
            )

        except Exception as e:
            logger.error(f"Multi-stage classification failed for page {page_number}: {e}")
            return self.classify(page_image, page_width, page_height, page_number)

    def _parse_multistage_response(
        self,
        response: str,
        page_width: float,
        page_height: float,
        page_number: int,
    ) -> PageClassification:
        """Parse multi-stage response with === markers"""
        # Find the classification between === markers
        cls_match = re.search(
            r'===CLASSIFICATION_START==\n(.*?)\n===CLASSIFICATION_END==',
            response, re.DOTALL
        )

        # Extract analysis (for debugging)
        analysis_match = re.search(
            r'===ANALYSIS_COMPLETE===\n(.*?)\n===ANALYSIS_COMPLETE===',
            response, re.DOTALL
        )

        if cls_match:
            try:
                json_str = cls_match.group(1).strip()
                result = json.loads(json_str)

                # Add reasoning from analysis section
                if analysis_match:
                    result['reasoning'] = analysis_match.group(1).strip()
                    result['reasoning_summary'] = result.get('reasoning_summary', '')

                return self._parse_classification_result(
                    result, page_width, page_height, page_number
                )
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse multi-stage JSON: {e}")

        # Fallback to regular parsing
        return self._parse_classification_result_safe(
            response, page_width, page_height, page_number
        )


# ============================================================================
# 2026: Multi-Step Focused Pipeline for Small Parameter Models
# ============================================================================

class MultiStepPageClassifier:
    """
    Multi-step page classifier that chains focused single-purpose prompts.

    Instead of one complex prompt, runs multiple focused prompts in sequence:
    1. Page type detection
    2. Column/layout detection
    3. Table detection
    4. Image detection
    5. Header/section detection
    6. Reading order detection
    7. Artifact detection
    8. Strategy selection

    Each prompt does ONE thing well, resulting in higher accuracy for small models.
    """

    def __init__(self, qwen_client: QwenVLClient):
        """Initialize the multi-step classifier"""
        self.qwen_client = qwen_client

    def classify_multi_step(
        self,
        page_image: bytes,
        page_width: float,
        page_height: float,
        page_number: int = 1,
    ) -> PageClassification:
        """
        Synchronous wrapper for multi-step classification.

        Runs the async method in an event loop for sync contexts.

        Args:
            page_image: Page image as bytes
            page_width: Page width in PDF points
            page_height: Page height in PDF points
            page_number: Page number

        Returns:
            Complete PageClassification with merged results from all steps
        """
        import asyncio

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        return loop.run_until_complete(
            self.aclassify_multi_step(
                page_image, page_width, page_height, page_number
            )
        )

    async def aclassify_multi_step(
        self,
        page_image: bytes,
        page_width: float,
        page_height: float,
        page_number: int = 1,
    ) -> PageClassification:
        """
        Classify a page using hybrid approach: reasoning for analysis, instruct for extraction.

        Hybrid Pipeline:
        - Step 1: Reasoning model (task="classify") - Initial page analysis
        - Steps 2-8: Instruct model (task="extract") - Focused extraction prompts

        This yields higher accuracy than single complex prompts for small models.

        Args:
            page_image: Page image as bytes
            page_width: Page width in PDF points
            page_height: Page height in PDF points
            page_number: Page number

        Returns:
            Complete PageClassification with merged results from all steps
        """
        from deep_parser.models.prompts import (
            get_reasoning_classification_prompt,
            get_page_type_prompt,
            get_column_detection_prompt,
            get_table_detection_prompt,
            get_header_detection_prompt,
            get_image_detection_prompt,
            get_reading_order_detection_prompt,
            get_artifact_detection_prompt,
            get_strategy_selection_prompt,
        )
        import asyncio

        results = {}
        errors = []

        # Step 1: REASONING MODEL - Initial page classification/analysis
        # This tells us what we're dealing with
        try:
            results['page_type'] = await self.qwen_client.acomplete(
                image=page_image,
                prompt=get_reasoning_classification_prompt(),
                response_format="json",
                task="classify",  # Uses reasoning model
            )
            logger.debug(f"Step 1 (reasoning classification): {results['page_type']}")
        except Exception as e:
            logger.error(f"Step 1 (reasoning classification) failed: {e}")
            results['page_type'] = {"page_type": "complex_layout", "is_image_based": False, "confidence": 0.5, "layout_complexity": "complex", "column_count": 1, "has_tables": False, "has_images": False}
            errors.append("page_type")

        # Steps 2-8: INSTRUCT MODEL - Focused extraction prompts
        # Now we know what to look for, use fast instruct model

        # Step 2: Column/layout detection
        try:
            results['columns'] = await self.qwen_client.acomplete(
                image=page_image,
                prompt=get_column_detection_prompt(),
                response_format="json",
                task="extract",  # Uses instruct model
            )
        except Exception as e:
            logger.error(f"Step 2 (columns) failed: {e}")
            results['columns'] = {"column_count": 1, "columns": [], "layout_complexity": "simple"}
            errors.append("columns")

        # Step 3: Table detection
        try:
            results['tables'] = await self.qwen_client.acomplete(
                image=page_image,
                prompt=get_table_detection_prompt(),
                response_format="json",
                task="extract",  # Uses instruct model
            )
        except Exception as e:
            logger.error(f"Step 3 (tables) failed: {e}")
            results['tables'] = {"tables": []}
            errors.append("tables")

        # Step 4: Image detection
        try:
            results['images'] = await self.qwen_client.acomplete(
                image=page_image,
                prompt=get_image_detection_prompt(),
                response_format="json",
                task="extract",  # Uses instruct model
            )
        except Exception as e:
            logger.error(f"Step 4 (images) failed: {e}")
            results['images'] = {"images": []}
            errors.append("images")

        # Step 5: Header detection
        try:
            results['headers'] = await self.qwen_client.acomplete(
                image=page_image,
                prompt=get_header_detection_prompt(),
                response_format="json",
                task="extract",  # Uses instruct model
            )
        except Exception as e:
            logger.error(f"Step 5 (headers) failed: {e}")
            results['headers'] = {"headers": []}
            errors.append("headers")

        # Step 6: Reading order detection
        try:
            results['reading_order'] = await self.qwen_client.acomplete(
                image=page_image,
                prompt=get_reading_order_detection_prompt(),
                response_format="json",
                task="extract",  # Uses instruct model
            )
        except Exception as e:
            logger.error(f"Step 6 (reading order) failed: {e}")
            results['reading_order'] = {"reading_order": []}
            errors.append("reading_order")

        # Step 7: Artifact detection
        try:
            results['artifacts'] = await self.qwen_client.acomplete(
                image=page_image,
                prompt=get_artifact_detection_prompt(),
                response_format="json",
                task="extract",  # Uses instruct model
            )
        except Exception as e:
            logger.error(f"Step 7 (artifacts) failed: {e}")
            results['artifacts'] = {"artifacts": []}
            errors.append("artifacts")

        # Step 8: Strategy selection (uses results from previous steps)
        try:
            page_type_info = results.get('page_type', {})
            has_tables = bool(results.get('tables', {}).get('tables', []))
            has_images = bool(results.get('images', {}).get('images', []))
            layout_info = results.get('columns', {})
            complexity = layout_info.get('layout_complexity', 'simple')

            strategy_prompt = get_strategy_selection_prompt(
                page_type=page_type_info.get('page_type', 'complex_layout'),
                has_tables=has_tables,
                has_images=has_images,
                complexity=complexity,
            )

            results['strategy'] = await self.qwen_client.acomplete(
                image=page_image,
                prompt=strategy_prompt,
                response_format="json",
                task="extract",  # Uses instruct model
            )
        except Exception as e:
            logger.error(f"Step 8 (strategy) failed: {e}")
            results['strategy'] = {"extraction_strategy": "vl_full", "reasoning": "default to VL"}

        # Merge all results into PageClassification
        return self._merge_multi_step_results(results, page_width, page_height, page_number, errors)

    def _merge_multi_step_results(
        self,
        results: dict,
        page_width: float,
        page_height: float,
        page_number: int,
        errors: list[str],
    ) -> PageClassification:
        """Merge results from multi-step classification into PageClassification"""
        # Extract page type info (from reasoning model)
        page_type_info = results.get('page_type', {})
        page_type_str = page_type_info.get('page_type', 'complex_layout')
        is_image_based = page_type_info.get('is_image_based', False)
        confidence = page_type_info.get('confidence', 0.8)
        # Reasoning model provides layout_complexity, column_count, has_tables, has_images
        layout_complexity_str = page_type_info.get('layout_complexity', 'moderate')
        column_count = page_type_info.get('column_count', 1)

        # Extract columns (from instruct model - provides bbox details)
        columns_info = results.get('columns', {})
        column_data = columns_info.get('columns', [])
        columns = self._parse_columns(column_data, page_width, page_height)

        # Extract tables
        tables_info = results.get('tables', {})
        table_regions = tables_info.get('tables', [])

        # Extract images
        images_info = results.get('images', {})
        image_regions = images_info.get('images', [])

        # Extract headers
        headers_info = results.get('headers', {})
        header_regions = headers_info.get('headers', [])

        # Extract reading order
        reading_info = results.get('reading_order', {})
        reading_order_data = reading_info.get('reading_order', [])
        reading_order = self._parse_reading_order(reading_order_data, page_width, page_height)

        # Extract artifacts
        artifacts_info = results.get('artifacts', {})
        artifacts_data = artifacts_info.get('artifacts', [])
        artifacts = self._parse_artifacts(artifacts_data, page_width, page_height)

        # Extract strategy
        strategy_info = results.get('strategy', {})
        extraction_strategy_str = strategy_info.get('extraction_strategy', 'vl_full')

        # Build content_types list
        content_types = []
        if table_regions:
            content_types.append(ContentType.TABLE)
        if image_regions:
            content_types.append(ContentType.IMAGE)
        if reading_order_data:
            content_types.append(ContentType.TEXT)

        # Build PageClassification
        from deep_parser.models.schema import LayoutComplexity, ExtractionStrategy, PageType

        return PageClassification(
            page_type=PageType(page_type_str),
            content_types=content_types,
            layout_complexity=LayoutComplexity(layout_complexity_str),
            column_count=column_count,
            columns=columns,
            reading_order=reading_order,
            artifacts_to_exclude=artifacts,
            table_regions=table_regions,
            image_regions=image_regions,
            header_regions=header_regions,
            is_image_based=is_image_based,
            extraction_strategy=ExtractionStrategy(extraction_strategy_str),
            confidence=confidence,
            reasoning=f"Multi-step classification with {len(errors)} errors: {', '.join(errors) if errors else 'none'}",
        )
