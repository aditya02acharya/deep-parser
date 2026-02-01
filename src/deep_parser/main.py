"""
Main orchestration for VL-first document parsing.

Pipeline:
Load → Classify (VL) → Extract (based on strategy) → Stitch → Format

Updated for 2026: Better error handling, improved content extraction, and proper resource management.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from deep_parser.config import get_settings
from deep_parser.core.artifact_detector import PageArtifactDetector
from deep_parser.core.checkpoint import CheckpointManager
from deep_parser.core.document_loader import Document, DocumentLoader, check_pdf_encryption, is_pdf_searchable
from deep_parser.core.image_extractor import ImageExtractor
from deep_parser.core.page_classifier import PageClassifier, MultiStepPageClassifier
from deep_parser.core.preprocessor import Preprocessor
from deep_parser.core.section_parser import SectionParser
from deep_parser.core.table_extractor import TableExtractor
from deep_parser.core.text_extractor import TextExtractor
from deep_parser.llm.bedrock_client import BedrockClient
from deep_parser.llm.qwen_client import QwenVLClient
from deep_parser.models.schema import (
    BoundingBox,
    ContentItem,
    ContentType,
    DocumentResult,
    FileType,
    ImageData,
    PageClassification,
    QualityScore,
    TableData,
    TextData,
)
from deep_parser.output.formatter import OutputFormatter
from deep_parser.output.storage import StorageHandler
from deep_parser.utils.reading_order import ReadingOrderProcessor

logger = logging.getLogger(__name__)


# ============================================================================
# 2026: Cross-Page Context Tracking for Higher Accuracy
# ============================================================================

class CrossPageContextTracker:
    """
    Tracks context across pages for improved classification accuracy.

    Maintains:
    - Active sections that may continue across pages
    - Tables that may span multiple pages
    - Document-level state (headers, footers patterns)
    """

    def __init__(self):
        self.active_sections: dict[str, dict] = {}  # section_name -> {"page": n, "level": x}
        self.active_tables: list[dict] = []  # [{"page": n, "bbox": ..., "headers": [...]}]
        self.document_headers: list[str] = []  # Repeated headers across pages
        self.previous_classification: PageClassification | None = None

    def update_from_page(
        self,
        page_number: int,
        classification: PageClassification,
    ) -> dict[str, any]:
        """
        Update context from current page classification.

        Returns context dict for next page's classification.
        """
        context = {
            "previous_summary": self._summarize_previous_page(classification),
            "active_sections": list(self.active_sections.keys()),
            "active_tables": [
                f"Table at page {t['page']}" for t in self.active_tables
            ],
        }

        # Update active sections from headers
        for header_info in classification.header_regions:
            section_name = header_info.get("text", "").strip()
            if section_name:
                self.active_sections[section_name] = {
                    "page": page_number,
                    "level": header_info.get("level", 1),
                }

        # Track tables for potential continuation
        for table_info in classification.table_regions:
            if table_info.get("appears_truncated"):
                self.active_tables.append({
                    "page": page_number,
                    "bbox": table_info.get("bbox"),
                    "headers": [],  # Will be populated during extraction
                })

        # Remove completed sections (those not seen on this page)
        current_headers = {h.get("text", "") for h in classification.header_regions}
        self.active_sections = {
            name: info for name, info in self.active_sections.items()
            if name in current_headers or info["page"] == page_number
        }

        # Clear tables if page doesn't have truncated tables
        if not any(t.get("appears_truncated") for t in classification.table_regions):
            self.active_tables = []

        self.previous_classification = classification
        return context

    def _summarize_previous_page(self, classification: PageClassification) -> str:
        """Create a summary of the previous page for context"""
        parts = []
        parts.append(f"Page type: {classification.page_type}")

        if classification.active_sections:
            parts.append(f"Active sections: {', '.join(classification.active_sections)}")

        if classification.table_regions:
            parts.append(f"Tables detected: {len(classification.table_regions)}")

        if classification.extraction_strategy:
            parts.append(f"Strategy: {classification.extraction_strategy}")

        return ". ".join(parts)

    def should_merge_sections(
        self,
        current_sections: list[dict],
        previous_sections: list[dict],
    ) -> bool:
        """
        Determine if sections from previous and current page should merge.

        Uses VL to check if content flows naturally across the boundary.
        """
        # Simple heuristic: if last header on prev page matches first on current page
        if previous_sections and current_sections:
            prev_last = previous_sections[-1].get("text", "").strip().lower()
            curr_first = current_sections[0].get("text", "").strip().lower()

            # Check for similarity (e.g., "Introduction" on both pages)
            if prev_last and curr_first and prev_last == curr_first:
                return True

        return False

    def get_cross_page_prompt(
        self,
        page_number: int,
        classification: PageClassification,
    ) -> str | None:
        """
        Generate cross-page context prompt for next page classification.

        Only relevant if there's meaningful context to carry forward.
        """
        if not self.active_sections and not self.active_tables:
            return None

        from deep_parser.models.prompts import get_cross_page_context_prompt

        return get_cross_page_context_prompt(
            page_num=page_number,
            previous_summary=self._summarize_previous_page(classification),
            active_sections=list(self.active_sections.keys()),
            active_tables=[
                f"Table from page {t['page']}" for t in self.active_tables
            ],
        )


class DocumentParser:
    """
    Main document parser with VL-first orchestration.

    Pipeline for each page:
    1. Load document
    2. For each page:
       a. Render page as image
       b. CLASSIFY with VL model (critical first step)
          - Hybrid approach: Reasoning model for classification, Instruct for extraction
          - Uses multi-step focused prompts by default (RECOMMENDED for small models)
       c. Extract content based on classification strategy
       d. Apply reading order preservation
       e. Build sections
    3. Stitch cross-page tables
    4. Format output

    2026: Hybrid approach for optimal cost/accuracy:
    - Reasoning model: Initial page classification (1 call, slower but smarter)
    - Instruct model: Focused extraction prompts (7 calls, faster)
    """

    def __init__(
        self,
        qwen_client: Optional[QwenVLClient] = None,
        bedrock_client: Optional[BedrockClient] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        output_dir: Optional[Path] = None,
        use_cross_page_context: bool = True,
        use_focused_prompts: bool = True,
        use_reasoning_for_classification: bool = True,
        refine_table_bboxes: bool = False,
    ):
        """
        Initialize document parser.

        Args:
            qwen_client: Qwen VL client (created if not provided)
            bedrock_client: AWS Bedrock client (created if not provided)
            checkpoint_manager: Checkpoint manager (created if not provided)
            output_dir: Output directory
            use_cross_page_context: Track context across pages for better accuracy
            use_focused_prompts: Use multi-step focused prompts (RECOMMENDED for small models)
            use_reasoning_for_classification: Use hybrid approach (reasoning for classify, instruct for extract)
            refine_table_bboxes: Use VL to iteratively refine table bounding boxes (slower but more accurate)
        """
        settings = get_settings()

        # 2026: Feature flags
        self.use_cross_page_context = use_cross_page_context
        self.use_focused_prompts = use_focused_prompts
        self.use_reasoning_for_classification = use_reasoning_for_classification
        self.refine_table_bboxes = refine_table_bboxes

        # Initialize LLM clients with hybrid mode
        self.qwen_client = qwen_client or QwenVLClient(
            use_reasoning_for_classification=use_reasoning_for_classification
        )
        self.bedrock_client = bedrock_client or BedrockClient()

        # Initialize components
        self.loader = DocumentLoader()
        # 2026: Two preprocessors for optimized performance
        # - Low DPI (72) for classification (faster, sufficient for detection)
        # - High DPI (200) for table/image extraction (better quality)
        self.preprocessor_low_dpi = Preprocessor(dpi=72)
        self.preprocessor_high_dpi = Preprocessor(dpi=200)
        # Keep old name for backward compatibility (uses high DPI for quality)
        self.preprocessor = self.preprocessor_high_dpi
        self.page_classifier = PageClassifier(self.qwen_client)
        self.multi_step_classifier = MultiStepPageClassifier(self.qwen_client)
        self.table_extractor = TableExtractor(self.qwen_client)
        self.text_extractor = TextExtractor(self.qwen_client)
        # Pass actual output path string, not Path object
        output_dir_str = str(output_dir) if output_dir else settings.output_dir
        self.image_extractor = ImageExtractor(self.qwen_client, Path(output_dir_str))
        self.section_parser = SectionParser(self.qwen_client)
        self.artifact_detector = PageArtifactDetector(self.qwen_client)
        self.reading_order_processor = ReadingOrderProcessor()
        self.checkpoint_manager = checkpoint_manager or CheckpointManager()
        self.formatter = OutputFormatter()
        self.storage = StorageHandler(output_dir)

        # 2026: Cross-page context tracking
        self.context_tracker = CrossPageContextTracker()

    def parse_document(
        self,
        file_path: str | Path,
        use_checkpoint: bool = True,
        skip_completed: bool = True,
    ) -> DocumentResult:
        """
        Parse a document completely.

        Args:
            file_path: Path to document
            use_checkpoint: Whether to use checkpointing
            skip_completed: Whether to skip already processed pages

        Returns:
            Complete document result
        """
        file_path = Path(file_path)
        settings = get_settings()

        logger.info(f"Starting document parsing: {file_path}")

        # Check for encryption
        if file_path.suffix.lower() == ".pdf":
            if check_pdf_encryption(file_path):
                raise ValueError(f"PDF is encrypted and cannot be processed: {file_path}")

        # Load document
        doc = self.loader.load(file_path)
        doc_name = file_path.stem

        try:
            # Check for existing progress
            if use_checkpoint and skip_completed:
                resume_page = self.checkpoint_manager.get_resume_page(file_path, doc.page_count)
                if resume_page > doc.page_count:
                    logger.info("Document already fully processed")
                    # Load and return cached result
                    return self._load_cached_result(file_path)
            else:
                resume_page = 1

            # Load cached results for previously completed pages
            results = []
            classifications = []

            # Track successfully processed pages for correct progress tracking
            successfully_processed: set[int] = set()

            if resume_page > 1:
                from deep_parser.models.schema import PageContent
                completed_pages = self.checkpoint_manager.get_completed_pages(file_path)
                for page_num in sorted(completed_pages):
                    if page_num < resume_page:
                        cached = self.checkpoint_manager.load_checkpoint(file_path, page_num)
                        if cached:
                            try:
                                results.append(PageContent(**cached))
                                # Classification for cached pages may not be available
                                classifications.append(None)
                                successfully_processed.add(page_num)
                                logger.debug(f"Loaded cached result for page {page_num}")
                            except Exception as e:
                                logger.warning(f"Failed to load cached result for page {page_num}: {e}")

            # Process remaining pages
            for page_num in range(resume_page, doc.page_count + 1):
                page = doc.get_page(page_num - 1)  # 0-indexed

                try:
                    page_result, classification = self._parse_page(
                        page, doc_name, page_num, doc.file_type, file_path
                    )
                    results.append(page_result)
                    classifications.append(classification)
                    successfully_processed.add(page_num)

                    # Save checkpoint
                    if use_checkpoint:
                        self.checkpoint_manager.save_checkpoint(
                            file_path, page_num, page_result.model_dump()
                        )

                    logger.info(f"Processed page {page_num}/{doc.page_count}")

                except Exception as e:
                    logger.error(f"Failed to process page {page_num}: {e}")
                    self.checkpoint_manager.save_error(file_path, page_num, e)
                    if settings.fail_fast:
                        raise

            # Stitch cross-page tables
            results = self._stitch_cross_page_tables(results, classifications)

            # Build sections across pages
            results = self._merge_sections_across_pages(results)

            # Format final result
            result = self.formatter.format_document_result(
                source_file=str(file_path),
                file_type=doc.file_type,
                pages=results,
                metadata=doc.get_metadata(),
            )

            # Save result
            self.storage.save_json_result(result, doc_name)

            # Update progress - only mark pages that actually succeeded
            if use_checkpoint:
                self.checkpoint_manager.save_progress(
                    file_path, doc.page_count, successfully_processed
                )

            return result

        finally:
            doc.close()

    def _parse_page(
        self,
        page,
        doc_name: str,
        page_number: int,
        file_type: FileType,
        file_path: Path | None = None,
    ):
        """Parse a single page"""
        # Get page dimensions
        width, height = self.preprocessor.get_page_dimensions(page)
        rotation = self.preprocessor.get_page_rotation(page)

        # Check if page is blank
        is_blank = self.preprocessor.check_if_blank(page)
        if is_blank:
            blank_result = self.formatter.format_page_content(
                page_number=page_number,
                sections=[],
                artifacts=[],
                page_dims=(width, height),
                rotation=rotation,
                is_blank=True,
            )
            return blank_result, None

        # Check if page is searchable (image-based PDF)
        is_searchable = is_pdf_searchable(page)

        # Render page as image for VL classification (use low DPI for speed)
        page_image = self.preprocessor_low_dpi.render_page_as_image(page)

        # 2026: CLASSIFY FIRST - Check cache first, then classify
        # Try to load cached classification if file_path is provided
        classification = None
        if file_path:
            classification = self.checkpoint_manager.load_classification_cache(
                file_path, page_number
            )
            if classification:
                # Reconstruct PageClassification object from dict
                from deep_parser.models.schema import PageClassification
                try:
                    classification = PageClassification(**classification)
                    logger.debug(f"Using cached classification for page {page_number}")
                except Exception as e:
                    logger.warning(f"Failed to load cached classification: {e}")
                    classification = None

        # If no cache hit, do the classification
        if classification is None:
            # Priority: focused_prompts (multi-step) > regular
            if self.use_focused_prompts:
                # Use multi-step focused prompts for small models (RECOMMENDED)
                try:
                    classification = self.multi_step_classifier.classify_multi_step(
                        page_image, width, height, page_number
                    )
                except Exception as e:
                    logger.warning(f"Multi-step classification failed, falling back: {e}")
                    classification = self.page_classifier.classify(
                        page_image, width, height, page_number
                    )
            else:
                classification = self.page_classifier.classify(
                    page_image, width, height, page_number
                )

            # Save classification to cache if file_path is provided
            if file_path:
                self.checkpoint_manager.save_classification_cache(
                    file_path, page_number, classification.model_dump()
                )

        # Override is_image_based based on actual check
        if not is_searchable:
            classification.is_image_based = True

        # 2026: Update cross-page context tracker
        if self.use_cross_page_context:
            context = self.context_tracker.update_from_page(page_number, classification)
            # Store context in classification
            classification.active_sections = context.get("active_sections", [])
            if context.get("active_sections"):
                classification.continues_from_page = page_number - 1 if page_number > 1 else None

        # Detect artifacts
        artifacts = self.artifact_detector.detect_artifacts(
            page_image, width, height
        )

        # 2026: Refine table bboxes iteratively if enabled (slower but more accurate)
        if self.refine_table_bboxes and classification.table_regions:
            # Get initial bboxes
            from deep_parser.utils.bbox import create_bbox_from_normalized
            initial_bboxes = []
            for table_info in classification.table_regions:
                bbox_data = table_info.get("bbox", [])
                if len(bbox_data) == 4:
                    initial_bboxes.append(
                        create_bbox_from_normalized(
                            *bbox_data, width, height
                        )
                    )

            # Refine bboxes (run in background thread for sync method)
            if initial_bboxes:
                import asyncio
                import concurrent.futures

                def _refine_bboxes():
                    return asyncio.run(
                        self.table_extractor.refine_all_table_bboxes(
                            page_image, initial_bboxes, page_number
                        )
                    )

                try:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                        refined_results = executor.submit(_refine_bboxes)
                        refined_bboxes = refined_results.result(timeout=10)

                    # Update classification with refined bboxes
                    for i, (refined_bbox, _) in enumerate(refined_bboxes):
                        if i < len(classification.table_regions):
                            classification.table_regions[i]["bbox"] = [
                                refined_bbox.x0_norm,
                                refined_bbox.y0_norm,
                                refined_bbox.x1_norm,
                                refined_bbox.y1_norm,
                            ]
                except Exception as e:
                    logger.debug(f"BBox refinement skipped: {e}")

        # Extract content based on classification strategy
        content_items = self._extract_content(
            page, classification, doc_name, page_number, page_image, width, height
        )

        # 2026: Apply reading order processing for multi-column documents
        # This is critical for RAG - content must be in correct human reading order
        if content_items and classification.column_count > 1:
            # Detect column structure
            columns = self.reading_order_processor.detect_column_structure(
                width, height,
                vl_columns=classification.columns,
                traditional_columns=classification.column_count,
            )

            # Convert content_items to format expected by ReadingOrderProcessor
            content_regions = []
            for item in content_items:
                content_regions.append({
                    "type": item.type,
                    "bounding_box": item.bounding_box,
                    "data": item.data,
                })

            # Order content by reading order
            ordered_items = self.reading_order_processor.order_content_by_reading(
                content_regions,
                columns,
                vl_reading_order=classification.reading_order if classification.reading_order else None,
            )

            # Update content_items with new reading order
            if ordered_items:
                content_items = ordered_items
                logger.debug(f"Applied reading order processing for {len(content_items)} items on page {page_number}")

        # Build sections
        sections, header_y_positions = self.section_parser.extract_sections(
            classification.header_regions,
            width,
            height,
            page_number,
        )

        # Associate content with sections
        if sections and content_items:
            sections = self.section_parser.associate_content_with_sections(
                sections, content_items, classification, header_y_positions
            )

        # Format page result
        page_result = self.formatter.format_page_content(
            page_number=page_number,
            sections=sections,
            artifacts=artifacts,
            page_dims=(width, height),
            rotation=rotation,
            is_image_based=classification.is_image_based,
        )

        return page_result, classification

    def _extract_content(
        self,
        page,
        classification: PageClassification,
        doc_name: str,
        page_number: int,
        page_image: bytes,
        page_width: float,
        page_height: float,
    ) -> list[ContentItem]:
        """
        Extract content based on classification strategy.

        Returns list of ContentItem with proper structure.
        """
        import io
        from PIL import Image

        content_items: list[ContentItem] = []
        reading_order = 1

        # 2026: Re-render at high DPI for quality extraction crops
        # The input page_image is low DPI (for classification), but we need high DPI for crops
        page_image_high_dpi = self.preprocessor_high_dpi.render_page_as_image(page)
        img_dims = Image.open(io.BytesIO(page_image_high_dpi)).size
        img_width, img_height = img_dims

        # Get regions to exclude (tables, images will be extracted separately)
        regions_to_exclude: list[BoundingBox] = []

        strategy = classification.extraction_strategy.value

        if strategy == "vl_full":
            # VL extracts everything
            text = self.text_extractor._extract_with_vl(page, classification)
            if text.strip():
                content_items.append(
                    ContentItem(
                        type=ContentType.TEXT,
                        reading_order=reading_order,
                        data=TextData(text=text),
                        quality=QualityScore(
                            confidence=0.9,
                            extraction_method="vl",
                            validated=True,
                        ),
                    )
                )
                reading_order += 1

            # Extract tables with VL
            table_bboxes = self.page_classifier.get_table_regions(
                classification, page_width, page_height
            )
            for idx, bbox in enumerate(table_bboxes):
                try:
                    table_image = self.preprocessor.crop_region_from_image(
                        page_image_high_dpi, bbox, img_width, img_height
                    )
                    table = self.table_extractor.extract_table(
                        table_image, bbox, classification, page_number
                    )

                    content_items.append(
                        ContentItem(
                            type=ContentType.TABLE,
                            reading_order=reading_order,
                            bounding_box=bbox,
                            data=table,
                            quality=QualityScore(
                                confidence=0.9,
                                extraction_method="vl",
                                validated=True,
                            ),
                        )
                    )
                    reading_order += 1
                    regions_to_exclude.append(bbox)
                except Exception as e:
                    logger.warning(f"Failed to extract table {idx} on page {page_number}: {e}")

            # Extract images with VL
            if hasattr(classification, 'image_regions') and classification.image_regions:
                for idx, region in enumerate(classification.image_regions):
                    try:
                        bbox_data = region.get("bbox", [])
                        if len(bbox_data) == 4:
                            from deep_parser.utils.bbox import create_bbox_from_normalized
                            bbox = create_bbox_from_normalized(
                                *bbox_data, page_width, page_height
                            )
                            image_data = self.image_extractor._extract_single_image(
                                page, region, doc_name, page_number, idx,
                                page_image_high_dpi, img_width, img_height
                            )
                            if image_data and image_data.bounding_box:
                                regions_to_exclude.append(image_data.bounding_box)
                                content_items.append(
                                    ContentItem(
                                        type=ContentType.IMAGE,
                                        reading_order=reading_order,
                                        bounding_box=image_data.bounding_box,
                                        data=image_data,
                                        quality=QualityScore(
                                            confidence=0.9,
                                            extraction_method="vl",
                                            validated=True,
                                        ),
                                    )
                                )
                                reading_order += 1
                    except Exception as e:
                        logger.warning(f"Failed to extract image {idx} on page {page_number}: {e}")

        elif strategy == "hybrid_tables":
            # Traditional text, VL for tables
            # Extract tables first
            table_bboxes = self.page_classifier.get_table_regions(
                classification,
                page_width,
                page_height,
            )

            for idx, bbox in enumerate(table_bboxes):
                try:
                    table_image = self.preprocessor.crop_region_from_image(
                        page_image_high_dpi, bbox, img_width, img_height
                    )
                    table = self.table_extractor.extract_table(
                        table_image, bbox, classification, page_number
                    )

                    # Add table content item
                    content_items.append(
                        ContentItem(
                            type=ContentType.TABLE,
                            reading_order=reading_order,
                            bounding_box=bbox,
                            data=table,
                            quality=QualityScore(
                                confidence=0.9,
                                extraction_method="vl",
                                validated=True,
                            ),
                        )
                    )
                    reading_order += 1

                    # Add to exclusion list
                    regions_to_exclude.append(bbox)
                except Exception as e:
                    logger.warning(f"Failed to extract table {idx} on page {page_number}: {e}")

            # Extract text (excluding table regions)
            text = self.text_extractor.extract_text(page, classification, regions_to_exclude)
            if text.strip():
                content_items.append(
                    ContentItem(
                        type=ContentType.TEXT,
                        reading_order=reading_order,
                        data=TextData(text=text),
                        quality=QualityScore(
                            confidence=0.8,
                            extraction_method="traditional",
                            validated=False,
                        ),
                    )
                )

        elif strategy == "hybrid_images":
            # Traditional text, VL for images
            images = self.image_extractor.extract_images(
                page, classification, doc_name, page_number,
                page_image_high_dpi, img_width, img_height
            )

            # Get image bboxes to exclude
            for img in images:
                if img.bounding_box:
                    regions_to_exclude.append(img.bounding_box)
                    # Add image content item
                    content_items.append(
                        ContentItem(
                            type=ContentType.IMAGE,
                            reading_order=reading_order,
                            bounding_box=img.bounding_box,
                            data=img,
                            quality=QualityScore(
                                confidence=0.9,
                                extraction_method="vl",
                                validated=True,
                            ),
                        )
                    )
                    reading_order += 1

            text = self.text_extractor.extract_text(page, classification, regions_to_exclude)
            if text.strip():
                content_items.append(
                    ContentItem(
                        type=ContentType.TEXT,
                        reading_order=reading_order,
                        data=TextData(text=text),
                        quality=QualityScore(
                            confidence=0.8,
                            extraction_method="traditional",
                            validated=False,
                        ),
                    )
                )

        else:  # traditional_simple
            # Plain text extraction
            text = self.text_extractor.extract_text(page, classification)
            if text.strip():
                content_items.append(
                    ContentItem(
                        type=ContentType.TEXT,
                        reading_order=reading_order,
                        data=TextData(text=text),
                        quality=QualityScore(
                            confidence=0.8,
                            extraction_method="traditional",
                            validated=False,
                        ),
                    )
                )

        return content_items

    def _stitch_cross_page_tables(self, results, classifications):
        """
        Stitch tables that span multiple pages.

        Updates results in place with stitched table data and removes
        continuation tables from subsequent pages.
        """
        # Collect all tables with their locations for reconstruction
        # Also track the full item reference for removal
        table_locations: list[tuple[int, int, int, TableData]] = []  # page_num, section_idx, item_idx, table_data
        for page_num, page_result in enumerate(results):
            for section_idx, section in enumerate(page_result.sections):
                for item_idx, item in enumerate(section.content):
                    if item.type == ContentType.TABLE and item.data:
                        table_locations.append((page_num, section_idx, item_idx, item.data))

        # Group by page
        pages_count = len(results)
        all_pages_tables = [[] for _ in range(pages_count)]
        for page_num, section_idx, item_idx, table_data in table_locations:
            all_pages_tables[page_num].append(table_data)

        # Skip if no tables
        if not any(all_pages_tables):
            return results

        # Stitch tables using the extractor - returns (stitched_tables, skip_indices)
        stitched_page_tables, skip_indices = self.table_extractor.stitch_cross_page_tables(
            all_pages_tables, classifications
        )

        # Build map of which tables were consumed as continuations
        # Format: {page_num: set of table_indices to remove}
        tables_to_remove_by_page: dict[int, set[int]] = {i: set() for i in range(pages_count)}
        for page_num, table_idx in skip_indices:
            tables_to_remove_by_page[page_num].add(table_idx)

        # Update results: replace stitched tables and remove continuations
        for page_num, page_result in enumerate(results):
            stitched_tables = stitched_page_tables[page_num]
            tables_to_remove = tables_to_remove_by_page[page_num]

            table_idx = 0
            for section in page_result.sections:
                # Build new content list, skipping continuation tables
                new_content = []
                for item in section.content:
                    if item.type == ContentType.TABLE:
                        if table_idx in tables_to_remove:
                            # Skip this continuation table
                            table_idx += 1
                            continue
                        elif table_idx < len(stitched_tables):
                            # Update with stitched version
                            item.data = stitched_tables[table_idx]
                            new_content.append(item)
                            table_idx += 1
                        else:
                            # Keep original (shouldn't happen)
                            new_content.append(item)
                            table_idx += 1
                    else:
                        new_content.append(item)

                section.content = new_content

        return results

    def _merge_sections_across_pages(self, results):
        """
        Merge sections that continue across pages.

        Updates the first page's sections with merged sections from all pages.
        Other pages are kept for backward compatibility but their sections
        may be superseded by the merged sections on page 1.
        """
        if not results:
            return results

        all_sections = [page.sections for page in results]
        merged_sections = self.section_parser.merge_sections_across_pages(all_sections)

        # Apply merged sections to first page
        # This preserves the merged view while keeping all page data intact
        if merged_sections and results[0].sections is not None:
            results[0].sections = merged_sections
            logger.debug(f"Applied {len(merged_sections)} merged sections to first page")

        return results

    def _load_cached_result(self, file_path: Path) -> DocumentResult:
        """Load cached result from storage"""
        json_path = self.storage.json_dir / f"{file_path.stem}.json"

        if json_path.exists():
            data = self.storage.load_json_result(json_path)
            return DocumentResult(**data)

        raise FileNotFoundError(f"No cached result found for {file_path}")

    # ========== Async Methods ==========

    async def aparse_document(
        self,
        file_path: str | Path,
        use_checkpoint: bool = True,
        skip_completed: bool = True,
        max_concurrent_pages: int | None = None,
    ) -> DocumentResult:
        """
        Async version of parse_document with parallel page processing.

        Uses semaphore-based rate limiting to control API concurrency.

        Args:
            file_path: Path to document
            use_checkpoint: Enable checkpoint/resume
            skip_completed: Skip already processed pages
            max_concurrent_pages: Max concurrent page processing (None for unlimited)

        Returns:
            DocumentResult
        """
        import asyncio

        file_path = Path(file_path)
        settings = get_settings()
        doc_name = file_path.stem

        logger.info(f"Async parsing document: {file_path}")

        # Check if fully cached
        if use_checkpoint and skip_completed:
            try:
                return self._load_cached_result(file_path)
            except FileNotFoundError:
                pass

        # Load document
        doc = self.loader.load(file_path)

        try:
            # Get semaphore for rate limiting
            if max_concurrent_pages is None:
                from deep_parser.llm.qwen_client import get_qwen_semaphore
                semaphore = get_qwen_semaphore()
            else:
                semaphore = asyncio.Semaphore(max_concurrent_pages)

            # Load existing checkpoints
            completed_pages: set[int] = set()
            if use_checkpoint:
                completed_pages = self.checkpoint_manager.get_completed_pages(file_path)

            # Load cached results for completed pages
            from deep_parser.models.schema import PageContent
            results_by_page: dict[int, tuple[PageContent, PageClassification | None]] = {}
            classifications_by_page: dict[int, PageClassification | None] = {}
            # Track successfully processed pages for correct progress tracking
            successfully_processed: set[int] = set()

            if completed_pages and skip_completed:
                for page_num in completed_pages:
                    cached = self.checkpoint_manager.load_checkpoint(file_path, page_num)
                    if cached:
                        try:
                            results_by_page[page_num] = (PageContent(**cached), None)
                            successfully_processed.add(page_num)
                            logger.debug(f"Loaded cached result for page {page_num}")
                        except Exception as e:
                            logger.warning(f"Failed to load cached result for page {page_num}: {e}")

            # Create tasks for pages that need processing
            tasks = []
            task_page_numbers = []
            for page in doc.pages:
                page_num = page.number + 1  # 1-indexed

                # Skip if completed and skip_completed is True
                if skip_completed and page_num in completed_pages:
                    continue

                task = self._aparse_page_with_checkpoint(
                    page=page,
                    doc_name=doc_name,
                    page_number=page_num,
                    file_type=doc.file_type,
                    file_path=file_path,
                    use_checkpoint=use_checkpoint,
                    semaphore=semaphore,
                )
                tasks.append(task)
                task_page_numbers.append(page_num)

            # Process pages concurrently with semaphore control
            if tasks:
                page_results = await asyncio.gather(*tasks, return_exceptions=True)

                # Separate successful results from exceptions
                for i, result in enumerate(page_results):
                    page_num = task_page_numbers[i]
                    if isinstance(result, Exception):
                        logger.error(f"Page {page_num} failed: {result}")
                        if settings.fail_fast:
                            raise result
                        # Add placeholder result for failed page
                        placeholder = self.formatter.format_page_content(
                            page_number=page_num,
                            sections=[],
                            artifacts=[],
                            page_dims=(0, 0),
                            rotation=0,
                            is_blank=False,
                        )
                        results_by_page[page_num] = (placeholder, None)
                    else:
                        page_result, classification = result
                        results_by_page[page_num] = (page_result, classification)
                        successfully_processed.add(page_num)

            # Build results and classifications in page-number order
            results = []
            classifications = []
            for page_num in sorted(results_by_page.keys()):
                page_result, classification = results_by_page[page_num]
                results.append(page_result)
                classifications.append(classification)

            # Stitch cross-page tables
            results = self._stitch_cross_page_tables(results, classifications)

            # Build sections across pages
            results = self._merge_sections_across_pages(results)

            # Format final result
            result = self.formatter.format_document_result(
                source_file=str(file_path),
                file_type=doc.file_type,
                pages=results,
                metadata=doc.get_metadata(),
            )

            # Save result
            self.storage.save_json_result(result, doc_name)

            # Update progress - only mark pages that actually succeeded
            if use_checkpoint:
                self.checkpoint_manager.save_progress(
                    file_path, doc.page_count, successfully_processed
                )

            return result

        finally:
            doc.close()

    async def _aparse_page_with_checkpoint(
        self,
        page,
        doc_name: str,
        page_number: int,
        file_type: FileType,
        file_path: Path,
        use_checkpoint: bool,
        semaphore: asyncio.Semaphore,
    ):
        """
        Parse a single page with checkpoint support and semaphore control.

        Returns tuple of (page_result, classification).
        """
        async with semaphore:
            # Check if cached
            if use_checkpoint:
                cached = self.checkpoint_manager.load_checkpoint(file_path, page_number)
                if cached:
                    from deep_parser.models.schema import PageContent
                    return PageContent(**cached), None

            # Parse the page
            result = await self._aparse_page(
                page, doc_name, page_number, file_type
            )

            # Save checkpoint
            if use_checkpoint:
                page_result, classification = result
                self.checkpoint_manager.save_checkpoint(
                    file_path, page_number, page_result.model_dump()
                )

            logger.info(f"Async processed page {page_number}")
            return result

    async def _aparse_page(
        self,
        page,
        doc_name: str,
        page_number: int,
        file_type: FileType,
    ):
        """Async version of _parse_page"""
        import asyncio

        # Get page dimensions (blocking, run in thread pool)
        width, height = await asyncio.to_thread(
            self.preprocessor.get_page_dimensions, page
        )
        rotation = await asyncio.to_thread(
            self.preprocessor.get_page_rotation, page
        )

        # Check if page is blank
        is_blank = await asyncio.to_thread(
            self.preprocessor.check_if_blank, page
        )
        if is_blank:
            blank_result = self.formatter.format_page_content(
                page_number=page_number,
                sections=[],
                artifacts=[],
                page_dims=(width, height),
                rotation=rotation,
                is_blank=True,
            )
            return blank_result, None

        # Check if page is searchable
        is_searchable = is_pdf_searchable(page)

        # Render page as image (blocking) - use low DPI for classification
        page_image = await asyncio.to_thread(
            self.preprocessor_low_dpi.render_page_as_image, page
        )

        # CLASSIFY FIRST - async VL classification
        # Priority: focused_prompts (multi-step) > regular
        if self.use_focused_prompts:
            # Use multi-step focused prompts for small models (RECOMMENDED)
            try:
                classification = await self.multi_step_classifier.aclassify_multi_step(
                    page_image, width, height, page_number
                )
            except Exception as e:
                logger.warning(f"Multi-step classification failed, falling back: {e}")
                classification = await self.page_classifier.aclassify(
                    page_image, width, height, page_number
                )
        else:
            classification = await self.page_classifier.aclassify(
                page_image, width, height, page_number
            )

        # Override is_image_based based on actual check
        if not is_searchable:
            classification.is_image_based = True

        # 2026: Update cross-page context tracker (async path)
        if self.use_cross_page_context:
            # Update context tracker (this is fast, no need for async)
            context = self.context_tracker.update_from_page(page_number, classification)
            # Store context in classification
            classification.active_sections = context.get("active_sections", [])
            if context.get("active_sections"):
                classification.continues_from_page = page_number - 1 if page_number > 1 else None

        # Detect artifacts (async)
        artifacts = await asyncio.to_thread(
            self.artifact_detector.detect_artifacts,
            page_image, width, height
        )

        # Extract content based on classification strategy
        content_items = await self._aextract_content(
            page, classification, doc_name, page_number, page_image, width, height
        )

        # 2026: Apply reading order processing for multi-column documents
        # This is critical for RAG - content must be in correct human reading order
        if content_items and classification.column_count > 1:
            # Detect column structure
            columns = await asyncio.to_thread(
                self.reading_order_processor.detect_column_structure,
                width, height,
                classification.columns,
                classification.column_count,
            )

            # Convert content_items to format expected by ReadingOrderProcessor
            content_regions = []
            for item in content_items:
                content_regions.append({
                    "type": item.type,
                    "bounding_box": item.bounding_box,
                    "data": item.data,
                })

            # Order content by reading order
            ordered_items = await asyncio.to_thread(
                self.reading_order_processor.order_content_by_reading,
                content_regions,
                columns,
                classification.reading_order if classification.reading_order else None,
            )

            # Update content_items with new reading order
            if ordered_items:
                content_items = ordered_items
                logger.debug(f"Applied reading order processing for {len(content_items)} items on page {page_number}")

        # Build sections
        result = await asyncio.to_thread(
            self.section_parser.extract_sections,
            classification.header_regions,
            width,
            height,
            page_number,
        )
        sections, header_y_positions = result if len(result) == 2 else (result, [])

        # Associate content with sections
        if sections and content_items:
            sections = await asyncio.to_thread(
                self.section_parser.associate_content_with_sections,
                sections, content_items, classification, header_y_positions
            )

        # Format page result
        page_result = self.formatter.format_page_content(
            page_number=page_number,
            sections=sections,
            artifacts=artifacts,
            page_dims=(width, height),
            rotation=rotation,
            is_image_based=classification.is_image_based,
        )

        return page_result, classification

    async def _aextract_content(
        self,
        page,
        classification: PageClassification,
        doc_name: str,
        page_number: int,
        page_image: bytes,
        page_width: float,
        page_height: float,
    ) -> list[ContentItem]:
        """
        Async version of _extract_content.

        Extract content based on classification strategy.
        """
        import asyncio
        import io

        content_items: list[ContentItem] = []
        reading_order = 1
        strategy = classification.extraction_strategy.value

        # 2026: Re-render at high DPI for quality extraction crops
        # The input page_image is low DPI (for classification), but we need high DPI for crops
        page_image_high_dpi = await asyncio.to_thread(
            self.preprocessor_high_dpi.render_page_as_image, page
        )
        from PIL import Image
        img_dims = Image.open(io.BytesIO(page_image_high_dpi)).size
        img_width, img_height = img_dims

        # Get table bboxes safely
        table_bboxes = []
        if hasattr(classification, 'table_regions') and classification.table_regions:
            for region in classification.table_regions:
                if isinstance(region, dict) and "bbox" in region:
                    bbox_data = region["bbox"]
                    if len(bbox_data) == 4:
                        from deep_parser.utils.bbox import create_bbox_from_normalized
                        table_bboxes.append(
                            create_bbox_from_normalized(
                                *bbox_data, page_width, page_height
                            )
                        )

        if strategy == "vl_full":
            # VL extracts everything
            text = await asyncio.to_thread(
                self.text_extractor._extract_with_vl, page, classification
            )
            if text.strip():
                content_items.append(
                    ContentItem(
                        type=ContentType.TEXT,
                        reading_order=reading_order,
                        data=TextData(text=text),
                        quality=QualityScore(
                            confidence=0.9,
                            extraction_method="vl",
                            validated=True,
                        ),
                    )
                )
                reading_order += 1

            # Extract tables with VL
            for i, bbox in enumerate(table_bboxes):
                # Use crop_region_from_image with actual pixel dimensions
                table_image = self.preprocessor.crop_region_from_image(
                    page_image_high_dpi, bbox, img_width, img_height
                )
                table_data = await self.table_extractor.aextract_table(table_image, bbox, classification)
                content_items.append(
                    ContentItem(
                        type=ContentType.TABLE,
                        reading_order=reading_order,
                        data=table_data,
                        bounding_box=bbox,
                        quality=QualityScore(
                            confidence=0.9,
                            extraction_method="vl",
                            validated=True,
                        ),
                    )
                )
                reading_order += 1

            # Extract images with VL
            for i, region in enumerate(getattr(classification, 'image_regions', [])):
                bbox_data = region.get("bbox", [])
                if len(bbox_data) == 4:
                    from deep_parser.utils.bbox import create_bbox_from_normalized
                    bbox = create_bbox_from_normalized(
                        *bbox_data, page_width, page_height
                    )
                    # Extract image bytes using preprocessor with actual pixel dimensions
                    image_bytes = self.preprocessor.crop_region_from_image(
                        page_image_high_dpi, bbox, img_width, img_height
                    )

                    # Generate description using VL (async version)
                    description = await self.image_extractor._adescribe_image(image_bytes)

                    # Create ImageData directly
                    from deep_parser.models.schema import ImageData, ImageType
                    image_data = ImageData(
                        image_type=ImageType(region.get("type", "photo")),
                        bounding_box=bbox,
                        caption=description.get("caption_text") if description else None,
                        semantic_description=description.get("description") if description else None,
                        file_path=None,  # Not saved in async path
                        has_caption=region.get("has_caption", False),
                    )
                    content_items.append(
                        ContentItem(
                            type=ContentType.IMAGE,
                            reading_order=reading_order,
                            data=image_data,
                            bounding_box=bbox,
                        )
                    )
                    reading_order += 1

        elif strategy == "hybrid_tables":
            # Traditional text, VL for tables
            text = await asyncio.to_thread(
                self.text_extractor.extract_text, page, classification
            )
            if text.strip():
                content_items.append(
                    ContentItem(
                        type=ContentType.TEXT,
                        reading_order=reading_order,
                        data=TextData(text=text),
                        quality=QualityScore(
                            confidence=0.8,
                            extraction_method="traditional",
                            validated=False,
                        ),
                    )
                )
                reading_order += 1

            # Extract tables with VL
            for i, bbox in enumerate(table_bboxes):
                # Use crop_region_from_image with actual pixel dimensions
                table_image = self.preprocessor.crop_region_from_image(
                    page_image_high_dpi, bbox, img_width, img_height
                )
                table_data = await self.table_extractor.aextract_table(table_image, bbox, classification)
                content_items.append(
                    ContentItem(
                        type=ContentType.TABLE,
                        reading_order=reading_order,
                        data=table_data,
                        bounding_box=bbox,
                        quality=QualityScore(
                            confidence=0.9,
                            extraction_method="vl",
                            validated=True,
                        ),
                    )
                )
                reading_order += 1

        else:  # traditional_simple
            # Plain text extraction
            text = await asyncio.to_thread(
                self.text_extractor.extract_text, page, classification
            )
            if text.strip():
                content_items.append(
                    ContentItem(
                        type=ContentType.TEXT,
                        reading_order=reading_order,
                        data=TextData(text=text),
                        quality=QualityScore(
                            confidence=0.8,
                            extraction_method="traditional",
                            validated=False,
                        ),
                    )
                )

        return content_items


def parse_document(
    file_path: str | Path,
    output_dir: str | Path | None = None,
    use_checkpoint: bool = True,
) -> DocumentResult:
    """
    Convenience function to parse a document.

    Args:
        file_path: Path to document
        output_dir: Output directory
        use_checkpoint: Whether to use checkpointing

    Returns:
        DocumentResult
    """
    parser = DocumentParser(output_dir=output_dir)
    return parser.parse_document(file_path, use_checkpoint=use_checkpoint)


# ========== Async Support ==========

async def parse_document_async(
    file_path: str | Path,
    output_dir: str | Path | None = None,
    use_checkpoint: bool = True,
    max_concurrent_pages: int | None = None,
) -> DocumentResult:
    """
    Async convenience function to parse a document with parallel page processing.

    Args:
        file_path: Path to document
        output_dir: Output directory
        use_checkpoint: Whether to use checkpointing
        max_concurrent_pages: Maximum concurrent page processing (None for unlimited)

    Returns:
        DocumentResult
    """
    parser = DocumentParser(output_dir=output_dir)
    return await parser.aparse_document(
        file_path, use_checkpoint=use_checkpoint, max_concurrent_pages=max_concurrent_pages
    )
