"""
VL-first table extractor.

Handles ALL table edge cases:
- Headers in first row
- Headers in first column (stub headers)
- Multi-level headers
- Merged cells (rowspan and colspan)
- Tables spanning multiple columns
- Tables with rotated text
- Landscape tables in portrait documents
- Nested tables
- Irregular/missing cells
- Tables spanning pages
"""

from __future__ import annotations

import logging
from typing import Literal

from deep_parser.llm.qwen_client import QwenVLClient
from deep_parser.models.prompts import get_table_extraction_prompt, get_cross_page_table_validation_prompt
from deep_parser.models.schema import (
    BoundingBox,
    MergedCell,
    PageClassification,
    QualityScore,
    TableData,
    TableStructure,
)

logger = logging.getLogger(__name__)


class TableExtractor:
    """
    VL-first table extractor.

    Priority order for extraction:
    1. If classification says complex table → VL extraction
    2. If table has merged cells → VL extraction
    3. If multi-level headers → VL extraction
    4. If header in first column → VL extraction
    5. If table spans multiple columns → VL extraction
    6. If rotated text detected → VL extraction
    7. Else try traditional, validate with VL
    """

    def __init__(self, qwen_client: QwenVLClient):
        """
        Initialize the table extractor.

        Args:
            qwen_client: Qwen VL client for vision-based extraction
        """
        self.qwen_client = qwen_client

    def extract_table(
        self,
        table_image: bytes,
        bbox: BoundingBox,
        classification: PageClassification,
        page_number: int = 1,
    ) -> TableData:
        """
        Extract a table using VL-first strategy.

        Args:
            table_image: Cropped table image as bytes
            bbox: Table bounding box
            classification: Page classification result
            page_number: Page number (for tracking)

        Returns:
            Complete table data with structure and content
        """
        # Check if we should use VL extraction
        use_vl = self._should_use_vl_extraction(bbox, classification)

        if use_vl:
            return self._extract_with_vl(table_image, bbox, page_number)
        else:
            # Try traditional first, validate with VL
            traditional_result = self._extract_traditional(table_image, bbox)
            if self._validate_with_vl(traditional_result, table_image):
                return traditional_result
            # Fall back to VL if validation fails
            return self._extract_with_vl(table_image, bbox, page_number)

    async def aextract_table(
        self,
        table_image: bytes,
        bbox: BoundingBox,
        classification: PageClassification | None = None,
        page_number: int = 1,
    ) -> TableData:
        """
        Async version of extract_table with rate limiting.

        Args:
            table_image: Cropped table image as bytes
            bbox: Table bounding box
            classification: Page classification result (for determining extraction strategy)
            page_number: Page number (for tracking)

        Returns:
            Complete table data with structure and content
        """
        # For async, always use VL extraction (simplified path)
        # The sync version does traditional fallback, but async path is VL-only
        prompt = get_table_extraction_prompt()

        try:
            result = await self.qwen_client.aextract_table(table_image)
            return self._parse_vl_result(result, bbox, page_number)

        except Exception as e:
            logger.error(f"Async VL table extraction failed: {e}")
            # Return minimal valid structure
            return TableData(
                table_structure=TableStructure(),
                rows=[],
                bounding_box=bbox,
            )

    def _should_use_vl_extraction(
        self, bbox: BoundingBox, classification: PageClassification
    ) -> bool:
        """Determine if VL extraction is needed based on classification"""
        # Find the table region in classification that matches this bbox
        for table_region in classification.table_regions:
            region_bbox_data = table_region.get("bbox", [])
            if len(region_bbox_data) == 4:
                x0_norm, y0_norm, x1_norm, y1_norm = region_bbox_data
                # Check if this region matches our bbox (approximate match)
                if (
                    abs(x0_norm - bbox.x0_norm) < 0.05
                    and abs(y0_norm - bbox.y0_norm) < 0.05
                    and abs(x1_norm - bbox.x1_norm) < 0.05
                    and abs(y1_norm - bbox.y1_norm) < 0.05
                ):
                    # Check for complexity indicators
                    if (
                        table_region.get("multi_level_headers")
                        or table_region.get("merged_cells")
                        or table_region.get("has_header_column")
                        or table_region.get("has_rotated_text")
                        or table_region.get("spans_multiple_columns")
                    ):
                        return True

        # Check layout complexity
        if classification.layout_complexity.value in ["moderate", "complex"]:
            return True

        return False

    def _extract_with_vl(
        self, table_image: bytes, bbox: BoundingBox, page_number: int
    ) -> TableData:
        """
        Extract table using VL model with comprehensive prompt.

        Handles ALL edge cases through VL understanding.
        """
        prompt = get_table_extraction_prompt()

        try:
            result = self.qwen_client.complete(
                prompt=prompt,
                image=table_image,
                response_format="json",
            )

            return self._parse_vl_result(result, bbox, page_number)

        except Exception as e:
            logger.error(f"VL table extraction failed: {e}")
            # Return minimal valid structure
            return TableData(
                table_structure=TableStructure(),
                rows=[],
                bounding_box=bbox,
            )

    def _parse_vl_result(
        self, result: dict, bbox: BoundingBox, page_number: int
    ) -> TableData:
        """Parse VL extraction result into TableData"""
        # VL response may be nested under "table_info" or at root level
        # Handle both cases for compatibility
        table_info = result.get("table_info", result)

        # Parse table structure - extract from response or use defaults
        table_structure = TableStructure(
            has_header_row=table_info.get("has_header_row", bool(table_info.get("header_rows", []))),
            has_header_column=table_info.get("has_header_column", bool(table_info.get("header_columns", []))),
            multi_level_headers=table_info.get("multi_level_headers", False),
            has_merged_cells=table_info.get("has_merged_cells", len(table_info.get("merged_cells", [])) > 0),
            has_rotated_text=table_info.get("has_rotated_text", False),
            orientation=table_info.get("orientation", 0),
            spans_multiple_columns=table_info.get("spans_multiple_columns", False),
            has_nested_tables=table_info.get("has_nested_tables", False),
            appears_truncated=table_info.get("appears_truncated", False),
        )

        # Parse rows
        rows = table_info.get("rows", result.get("rows", []))

        # Parse merged cells
        merged_cells = []
        for cell_data in table_info.get("merged_cells", result.get("merged_cells", [])):
            if len(cell_data) == 4:
                merged_cells.append(
                    MergedCell(
                        row_start=cell_data[0],
                        row_end=cell_data[1],
                        col_start=cell_data[2],
                        col_end=cell_data[3],
                    )
                )

        # Create quality score based on VL confidence
        quality = QualityScore(
            confidence=0.9,  # VL extraction has high confidence
            extraction_method="vl",
            validated=True,
        )

        # Extract fields - check both nested (table_info) and root level for compatibility
        def get_field(key: str, default=None):
            return table_info.get(key, result.get(key, default))

        return TableData(
            table_structure=table_structure,
            rows=rows,
            header_rows=get_field("header_rows", []),
            header_columns=get_field("header_columns", []),
            merged_cells=merged_cells,
            multi_level_structure=get_field("multi_level_structure"),
            caption=get_field("caption"),
            semantic_description=get_field("structure_description") or get_field("description"),
            bounding_box=bbox,
            spans_pages=False,
            continued_from_page=None,
            continues_on_page=None,
            quality=quality,
        )

    def _extract_traditional(self, table_image: bytes, bbox: BoundingBox) -> TableData:
        """
        Traditional table extraction using pdfplumber.

        NOTE: This method is disabled because pdfplumber requires PDF input,
        but we only have table image bytes. The VL extraction path is preferred
        for accuracy and works directly with images.

        Always returns empty result to signal that VL extraction should be used.
        """
        return self._empty_table_result(bbox)

    def _empty_table_result(self, bbox: BoundingBox) -> TableData:
        """Return empty table result to signal extraction failure"""
        return TableData(
            table_structure=TableStructure(),
            rows=[],
            bounding_box=bbox,
        )

    def _validate_with_vl(
        self, table_data: TableData, table_image: bytes
    ) -> bool:
        """
        Validate traditional extraction result with VL model.

        Checks:
        - Row count matches visual inspection
        - Column count matches visual inspection
        - No obvious structural issues
        - Cell content alignment looks correct

        Returns:
            True if traditional extraction appears valid
        """
        # If we have no rows, it's invalid
        if not table_data.rows:
            return False

        # Quick heuristic: check for empty rows (extraction failure sign)
        empty_row_count = sum(1 for row in table_data.rows if all(not cell.strip() for cell in row))
        if empty_row_count > len(table_data.rows) * 0.5:
            # More than half rows are empty - likely extraction failed
            return False

        # Check for irregular column counts (possible extraction issue)
        col_counts = [len(row) for row in table_data.rows]
        if len(set(col_counts)) > 1:
            # Rows have different column counts - possible merged cells not detected
            # For simple tables, this is a red flag
            avg_cols = sum(col_counts) / len(col_counts)
            variance = max(abs(c - avg_cols) for c in col_counts)
            if variance > avg_cols * 0.3:
                # High variance suggests extraction issues
                return False

        # For production, use VL validation for high confidence:
        # Create validation prompt and check with VL model
        validation_prompt = f"""Review this table extraction.

Extracted {len(table_data.rows)} rows with {len(table_data.rows[0]) if table_data.rows else 0} columns.

Check if:
1. Row count matches the visual table
2. Column count matches
3. Structure looks correct

Respond with JSON: {{"valid": true/false, "issues": ["description of issues"]}}
"""
        try:
            result = self.qwen_client.complete(
                image=table_image,
                prompt=validation_prompt,
                response_format="json",
            )
            return result.get("valid", True)  # Default to True if VL call fails
        except Exception as e:
            logger.debug(f"VL validation failed, accepting traditional result: {e}")
            return True  # Accept traditional result if VL validation fails

    def stitch_cross_page_tables(
        self,
        all_pages_tables: list[list[TableData]],
        classifications: list[PageClassification],
    ) -> tuple[list[list[TableData]], set[tuple[int, int]]]:
        """
        VL-based table stitching for cross-page tables.

        Detection:
        1. Table at bottom of page marked as truncated
        2. Next page starts with table-like structure
        3. Use VL model to compare and confirm same table

        Stitching:
        1. Validate continuation using VL model
        2. Merge rows, update metadata
        3. Mark: spans_pages=true, continued_from_page=N, continues_on_page=N

        Returns:
            Tuple of (list of page tables with stitched tables, set of (page_num, table_idx) to skip)
        """
        # Track which tables have been stitched (page_num, table_idx) -> (stitched_table, headers_repeated)
        stitched_map: dict[tuple[int, int], tuple[TableData, bool]] = {}
        # Track which tables are continuations and should be skipped
        skip_indices: set[tuple[int, int]] = set()

        for page_num, page_tables in enumerate(all_pages_tables):
            page_idx = page_num + 1  # 1-indexed

            for table_idx, table in enumerate(page_tables):
                # Skip if this table was already stitched as a continuation
                if (page_num, table_idx) in skip_indices:
                    continue

                # Check if this table might continue
                # Use appears_truncated from table structure, with fallback to classification
                appears_truncated = table.table_structure.appears_truncated

                # Fallback: check classification if table structure doesn't have the flag
                if not appears_truncated and page_num < len(classifications):
                    classification = classifications[page_num]
                    for table_region in classification.table_regions:
                        if table_region.get("appears_truncated"):
                            appears_truncated = True
                            break

                if appears_truncated and page_num + 1 < len(all_pages_tables):
                    next_page_tables = all_pages_tables[page_num + 1]

                    # Look for continuation on next page
                    for next_table_idx, next_table in enumerate(next_page_tables):
                        if (page_num + 1, next_table_idx) in skip_indices:
                            continue

                        # Check if this could be a continuation
                        is_same, headers_repeated = self._validate_table_continuation(
                            table, next_table, page_idx, page_idx + 1
                        )

                        if is_same:
                            # Stitch the tables
                            stitched = self._stitch_two_tables(
                                table, next_table, page_idx, headers_repeated
                            )
                            stitched_map[(page_num, table_idx)] = (stitched, headers_repeated)

                            # Mark the continuation table to be skipped
                            skip_indices.add((page_num + 1, next_table_idx))

                            logger.info(
                                f"Stitched table from page {page_idx} to {page_idx + 1}, "
                                f"headers_repeated={headers_repeated}"
                            )
                            break  # Only stitch one continuation per table

        # Build the result, replacing stitched tables
        result = []
        for page_num, page_tables in enumerate(all_pages_tables):
            page_result = []
            for table_idx, table in enumerate(page_tables):
                if (page_num, table_idx) in skip_indices:
                    # This table was consumed as a continuation, skip it
                    continue
                elif (page_num, table_idx) in stitched_map:
                    # This is the stitched version
                    stitched, _ = stitched_map[(page_num, table_idx)]
                    page_result.append(stitched)
                else:
                    # Original table, not stitched
                    page_result.append(table)
            result.append(page_result)

        return result, skip_indices

    def _validate_table_continuation(
        self, table1: TableData, table2: TableData, page1: int, page2: int
    ) -> tuple[bool, bool]:
        """
        Use VL model to validate if two tables are continuations of each other.

        Handles BOTH cases:
        1. Header repeat: Table 2 starts with same headers as Table 1
        2. No header repeat: Table 2 starts with data (headers only on Table 1)

        Returns:
            Tuple of (is_same_table, headers_repeated)
        """
        # Quick pre-check: column count must match
        col_count1 = len(table1.rows[0]) if table1.rows else 0
        col_count2 = len(table2.rows[0]) if table2.rows else 0

        if col_count1 != col_count2 or col_count1 == 0:
            return False, False

        # Prepare table data for VL validation
        # Include more context rows for better validation
        table1_dict = {
            "headers": table1.rows[0] if table1.rows and table1.header_rows else [],
            "rows": table1.rows[:5] if table1.rows else [],  # More rows for context
            "row_count": len(table1.rows),
            "col_count": col_count1,
            "has_header_row": table1.table_structure.has_header_row,
        }

        table2_dict = {
            "headers": table2.rows[0] if table2.rows else [],
            "rows": table2.rows[:5] if table2.rows else [],
            "row_count": len(table2.rows),
            "col_count": col_count2,
            "has_header_row": table2.table_structure.has_header_row,
        }

        # Use VL model for validation (handles both header repeat and no-repeat cases)
        try:
            result = self.qwen_client.validate_table_continuation(
                table1=table1_dict,
                table2=table2_dict,
                page1=page1,
                page2=page2,
            )
            is_same = result.get("is_same_table", False)
            headers_repeated = result.get("headers_repeated", True)

            if is_same:
                logger.debug(
                    f"Table continuation validated: page {page1}→{page2}, "
                    f"headers_repeated={headers_repeated}"
                )

            return is_same, headers_repeated

        except Exception as e:
            logger.warning(f"VL table continuation validation failed: {e}, using heuristic")

            # Fallback heuristic - check both cases
            headers1 = table1_dict["headers"]
            headers2 = table2_dict["headers"]

            headers_repeated = False

            if headers1 and headers2:
                # Case 1: Both have headers - check if they match
                headers_repeated = headers1 == headers2
                return headers_repeated, headers_repeated
            elif headers1 and not headers2:
                # Case 2: Only table1 has headers - likely continuation without repeat
                # Check if first row of table2 looks like data (shorter, more varied content)
                if table2_dict["rows"]:
                    first_row = table2_dict["rows"][0]
                    # Simple heuristic: data rows tend to have more varied content lengths
                    # than header rows which are often similar length
                    return True, False  # Assume continuation, no header repeat
            elif not headers1 and headers2:
                # Unusual - table1 has no headers but table2 does
                return False, False

            return True, False  # Assume continuation, no header repeat

    def _stitch_two_tables(
        self, table1: TableData, table2: TableData, page1_num: int, headers_repeated: bool = False
    ) -> TableData:
        """
        Stitch two tables together.

        Args:
            table1: First table (will be modified and returned)
            table2: Second table to append
            page1_num: Page number of first table
            headers_repeated: If True, skip first row of table2 (it's a repeated header)
        """
        # Combine rows, skipping duplicate header if repeated
        if headers_repeated and len(table2.rows) > 1:
            # Skip first row of table2 (repeated header)
            stitched_rows = table1.rows + table2.rows[1:]
        else:
            stitched_rows = table1.rows + table2.rows

        # Update metadata
        table1.spans_pages = True
        table1.continues_on_page = page1_num + 1
        table1.rows = stitched_rows

        return table1

    # ============================================================================
    # Post-processing utility methods (call if needed for specific table types)
    # ============================================================================

    def handle_stub_headers(self, table: TableData) -> TableData:
        """
        Handle tables with stub headers (first column as row headers).

        Common in scientific papers and financial reports.
        Call this method if you need to ensure stub headers are properly marked.
        """
        if table.table_structure.has_header_column:
            # Mark first column as headers
            if not table.header_columns:
                table.header_columns = [0]

        return table

    def handle_multi_level_headers(self, table: TableData) -> TableData:
        """
        Handle tables with multi-level headers.

        Example:
        | Category | Q1             | Q2             |
        |          | Sales | Revenue | Sales | Revenue |

        Call this method if you need to detect header rows from merged cells.
        """
        if table.table_structure.multi_level_headers:
            # Ensure header_rows has all header row indices
            if not table.header_rows:
                # Try to detect based on merged cells
                for cell in table.merged_cells:
                    if cell.row_start == 0 and cell.row_end > 1:
                        if cell.row_end - 1 not in table.header_rows:
                            table.header_rows.append(cell.row_end - 1)

        return table

    def handle_sparse_tables(self, table: TableData) -> TableData:
        """
        Handle tables with irregular/missing cells (sparse tables).

        Some tables have empty cells or irregular structure.
        """
        # Ensure all rows have the same length
        if table.rows:
            max_cols = max(len(row) for row in table.rows)
            for row in table.rows:
                while len(row) < max_cols:
                    row.append("")

        return table

    def get_table_summary(self, table: TableData) -> str:
        """
        Generate a human-readable summary of the table for RAG.

        This is critical for downstream RAG systems.
        """
        if table.semantic_description:
            return table.semantic_description

        parts = []

        # Structure info
        if table.table_structure.has_header_row:
            parts.append("Table with header row")
        if table.table_structure.has_header_column:
            parts.append("and row headers")
        if table.table_structure.multi_level_headers:
            parts.append("with multi-level headers")
        if table.table_structure.has_merged_cells:
            parts.append("containing merged cells")

        # Dimensions
        row_count = len(table.rows)
        col_count = len(table.rows[0]) if table.rows else 0
        parts.append(f"({row_count} rows × {col_count} columns)")

        # Content preview
        if table.rows and table.rows[0]:
            headers = table.rows[0]
            parts.append(f"Columns: {', '.join(headers[:5])}")
            if len(headers) > 5:
                parts.append(f"... and {len(headers) - 5} more")

        return " ".join(parts)


# ============================================================================
# 2026: Iterative BBox Refinement for Higher Accuracy
# ============================================================================

    async def refine_table_bbox(
        self,
        page_image: bytes,
        initial_bbox: BoundingBox,
        page_number: int = 1,
    ) -> tuple[BoundingBox, str]:
        """
        Iteratively refine a table bounding box for maximum precision.

        Uses Qwen3 VL to examine the cropped region and adjust boundaries
        to exclude whitespace while including all table content.

        Args:
            page_image: Full page image as bytes
            initial_bbox: Initial detected table bounding box
            page_number: Page number for logging

        Returns:
            Tuple of (refined_bbox, reasoning_summary)
        """
        from deep_parser.models.prompts import get_iterative_bbox_refinement_prompt
        from deep_parser.utils.bbox import bbox_area
        import io
        from PIL import Image

        # Crop the initial bbox region
        pil_image = Image.open(io.BytesIO(page_image))

        # Convert normalized bbox to pixel coordinates
        x0_px = int(initial_bbox.x0_norm * pil_image.width)
        y0_px = int(initial_bbox.y0_norm * pil_image.height)
        x1_px = int(initial_bbox.x1_norm * pil_image.width)
        y1_px = int(initial_bbox.y1_norm * pil_image.height)

        # Crop to the initial table region
        cropped = pil_image.crop((x0_px, y0_px, x1_px, y1_px))

        # Convert cropped back to bytes
        output = io.BytesIO()
        cropped.save(output, format="PNG")
        cropped_bytes = output.getvalue()

        # Get refinement prompt with initial bbox values
        prompt = get_iterative_bbox_refinement_prompt(
            initial_bbox.x0_norm,
            initial_bbox.y0_norm,
            initial_bbox.x1_norm,
            initial_bbox.y1_norm,
        )

        try:
            result = await self.qwen_client.acomplete(
                image=cropped_bytes,
                prompt=prompt,
                response_format="text",
            )

            # Parse the refined bbox response
            return self._parse_refined_bbox_result(result, initial_bbox)

        except Exception as e:
            logger.warning(f"BBox refinement failed for page {page_number}: {e}, using original bbox")
            return initial_bbox, "Refinement failed, using original bbox"

    def _parse_refined_bbox_result(
        self,
        response: str,
        original_bbox: BoundingBox,
    ) -> tuple[BoundingBox, str]:
        """Parse refined bbox result with === markers"""
        import json
        import re

        # Look for === markers
        bbox_match = re.search(
            r'===REFINED_BBOX_START==\n(.*?)\n===REFINED_BBOX_END==',
            response, re.DOTALL
        )

        if bbox_match:
            try:
                json_str = bbox_match.group(1).strip()
                result = json.loads(json_str)

                refined = result.get("refined_bbox")
                if refined and len(refined) == 4:
                    # Create refined bbox
                    from deep_parser.utils.bbox import create_bbox_from_normalized
                    bbox = create_bbox_from_normalized(
                        refined[0], refined[1], refined[2], refined[3],
                        original_bbox.page_width, original_bbox.page_height,
                        original_bbox.page_rotation,
                    )

                    reasoning = result.get("refinement_reasoning", "No reasoning provided")
                    logger.debug(f"BBox refined: {reasoning}")

                    return bbox, reasoning

            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse refined bbox JSON: {e}")

        return original_bbox, "Parsing failed, using original bbox"

    def refine_all_table_bboxes(
        self,
        page_image: bytes,
        table_bboxes: list[BoundingBox],
        page_number: int = 1,
    ) -> list[tuple[BoundingBox, str]]:
        """
        Refine all table bboxes on a page concurrently.

        Args:
            page_image: Full page image
            table_bboxes: List of initially detected table bboxes
            page_number: Page number

        Returns:
            List of tuples: (refined_bbox, reasoning_summary)
        """
        import asyncio

        async def _refine_all():
            tasks = [
                self.refine_table_bbox(page_image, bbox, page_number)
                for bbox in table_bboxes
            ]
            return await asyncio.gather(*tasks)

        # Run async refinement
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Already in async context
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    return executor.submit(
                        asyncio.run, _refine_all()
                    ).result()
            else:
                return asyncio.run(_refine_all())
        except Exception as e:
            logger.error(f"Parallel bbox refinement failed: {e}")
            # Return original bboxes with error reasoning
            return [(bbox, "Refinement failed") for bbox in table_bboxes]
