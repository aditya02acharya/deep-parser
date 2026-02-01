"""
Reading order processor for preserving human reading order in multi-column documents.

This is CRITICAL for RAG systems - content must be in the correct reading order.
For multi-column layouts (academic papers, newspapers), read each column
top-to-bottom before moving to the next column.
"""

from typing import Literal

from deep_parser.models.schema import (
    BoundingBox,
    Column,
    ContentItem,
    ContentType,
    ReadingOrderItem,
)


class ReadingOrderProcessor:
    """
    Ensure content is in correct reading order for RAG.

    Multi-column documents (e.g., academic papers):
    - Column 1: content in top-to-bottom order
    - Column 2: content in top-to-bottom order
    - Reading order: all of col1, then all of col2

    Complex grid layouts:
    - Use VL model to determine correct sequence
    """

    def detect_column_structure(
        self,
        page_width: float,
        page_height: float,
        vl_columns: list[dict] | None = None,
        traditional_columns: int | None = None,
    ) -> list[Column]:
        """
        Detect column boundaries and order.

        Args:
            page_width: Page width in PDF points
            page_height: Page height in PDF points
            vl_columns: VL-detected columns from page classification
            traditional_columns: Number of columns from traditional detection

        Returns:
            List of Column objects with bbox and order
        """
        # Use VL-detected columns if available (higher accuracy)
        if vl_columns:
            return self._parse_vl_columns(vl_columns, page_width, page_height)

        # Fall back to traditional column detection
        if traditional_columns and traditional_columns > 1:
            return self._detect_traditional_columns(
                traditional_columns, page_width, page_height
            )

        # Default: single column
        return [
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
        ]

    def _parse_vl_columns(
        self, vl_columns: list[dict], page_width: float, page_height: float
    ) -> list[Column]:
        """Parse VL-detected columns into Column objects"""
        columns = []
        for col_data in vl_columns:
            bbox = col_data.get("bbox", [])
            if len(bbox) == 4:
                x0_norm, y0_norm, x1_norm, y1_norm = bbox
                x0_pdf = x0_norm * page_width
                y0_pdf = y0_norm * page_height
                x1_pdf = x1_norm * page_width
                y1_pdf = y1_norm * page_height

                columns.append(
                    Column(
                        id=col_data.get("id", len(columns) + 1),
                        bbox=BoundingBox(
                            x0_pdf=x0_pdf,
                            y0_pdf=y0_pdf,
                            x1_pdf=x1_pdf,
                            y1_pdf=y1_pdf,
                            x0_norm=x0_norm,
                            y0_norm=y0_norm,
                            x1_norm=x1_norm,
                            y1_norm=y1_norm,
                            page_width=page_width,
                            page_height=page_height,
                            page_rotation=0,
                        ),
                    )
                )
        return columns

    def _detect_traditional_columns(
        self, num_columns: int, page_width: float, page_height: float
    ) -> list[Column]:
        """
        Detect columns using simple heuristics (equi-width vertical split).

        This is a fallback when VL detection is not available.
        """
        columns = []
        col_width = page_width / num_columns

        for i in range(num_columns):
            x0_pdf = i * col_width
            x1_pdf = (i + 1) * col_width

            columns.append(
                Column(
                    id=i + 1,
                    bbox=BoundingBox(
                        x0_pdf=x0_pdf,
                        y0_pdf=0.0,
                        x1_pdf=x1_pdf,
                        y1_pdf=page_height,
                        x0_norm=x0_pdf / page_width,
                        y0_norm=0.0,
                        x1_norm=x1_pdf / page_width,
                        y1_norm=1.0,
                        page_width=page_width,
                        page_height=page_height,
                        page_rotation=0,
                    ),
                )
            )

        return columns

    def order_content_by_reading(
        self,
        content_regions: list[dict],
        columns: list[Column],
        vl_reading_order: list[ReadingOrderItem] | None = None,
    ) -> list[ContentItem]:
        """
        Order content by human reading order.

        Step 1: If VL reading order available, use it directly
        Step 2: Otherwise, assign each region to its column
        Step 3: Within each column: sort by y-coordinate (top-to-bottom)
        Step 4: Final order: col1 items (top→bottom), then col2 items (top→bottom), etc.

        Args:
            content_regions: Content regions to order
            columns: Column definitions
            vl_reading_order: VL-detected reading order (if available)

        Returns:
            Content items in correct reading order
        """
        if vl_reading_order:
            return self._order_from_vl_reading_order(content_regions, vl_reading_order)

        # Assign each content region to a column and order
        return self._order_by_column_heuristic(content_regions, columns)

    def _order_from_vl_reading_order(
        self,
        content_regions: list[dict],
        vl_reading_order: list[ReadingOrderItem],
    ) -> list[ContentItem]:
        """Order content using VL-detected reading order"""
        # Create a lookup map by content ID/bbox
        # Keep items without bboxes separately to preserve them
        content_map = {}
        items_without_bbox = []
        for region in content_regions:
            # Use bbox as key (rounded for matching)
            bbox = region.get("bounding_box")
            if bbox:
                key = self._bbox_to_key(bbox)
                content_map[key] = region
            else:
                # Store items without bboxes to preserve them
                items_without_bbox.append(region)

        # Build ordered content list from VL reading order
        ordered_items = []
        for order_item in vl_reading_order:
            key = self._bbox_to_key(order_item.bbox)
            if key in content_map:
                ordered_items.append(
                    ContentItem(
                        type=order_item.type,
                        reading_order=order_item.id,
                        bounding_box=order_item.bbox,
                        data=content_map[key].get("data"),
                    )
                )

        # Append items without bboxes at the end, preserving their order
        for item in items_without_bbox:
            ordered_items.append(
                ContentItem(
                    type=item.get("type", ContentType.TEXT),
                    reading_order=len(ordered_items) + 1,
                    bounding_box=None,
                    data=item.get("data"),
                )
            )

        return ordered_items

    def _order_by_column_heuristic(
        self, content_regions: list[dict], columns: list[Column]
    ) -> list[ContentItem]:
        """Order content using column-based heuristic (fallback)"""
        # Group content by column
        column_content: dict[int, list[dict]] = {col.id: [] for col in columns}
        # Keep items without bboxes separately to preserve them
        items_without_bbox = []

        for region in content_regions:
            bbox = region.get("bounding_box")
            if bbox:
                col_id = self._find_column_for_bbox(bbox, columns)
                column_content[col_id].append(region)
            else:
                # Store items without bboxes to preserve them
                items_without_bbox.append(region)

        # Sort content within each column by y-coordinate
        for col_id in column_content:
            column_content[col_id].sort(
                key=lambda r: r.get("bounding_box", {}).get("y0_pdf", 0)
            )

        # Combine columns in order
        ordered_items = []
        reading_order = 1

        for col in sorted(columns, key=lambda c: c.id):
            for region in column_content[col.id]:
                ordered_items.append(
                    ContentItem(
                        type=region.get("type", ContentType.TEXT),
                        reading_order=reading_order,
                        bounding_box=region.get("bounding_box"),
                        data=region.get("data"),
                    )
                )
                reading_order += 1

        # Append items without bboxes at the end, preserving their order
        for item in items_without_bbox:
            ordered_items.append(
                ContentItem(
                    type=item.get("type", ContentType.TEXT),
                    reading_order=reading_order,
                    bounding_box=None,
                    data=item.get("data"),
                )
            )
            reading_order += 1

        return ordered_items

    def _find_column_for_bbox(
        self, bbox: BoundingBox | dict, columns: list[Column]
    ) -> int:
        """Find which column a bounding box belongs to"""
        if isinstance(bbox, dict):
            x0 = bbox.get("x0_pdf", bbox.get("x0", 0))
            y0 = bbox.get("y0_pdf", bbox.get("y0", 0))
        else:
            x0 = bbox.x0_pdf
            y0 = bbox.y0_pdf

        # Check which column contains the center point of the bbox
        center_x = x0 + (bbox.get("x1_pdf", bbox.get("x1", x0)) - x0) / 2 if isinstance(bbox, dict) else (bbox.x0_pdf + bbox.x1_pdf) / 2

        for col in columns:
            if (
                col.bbox.x0_pdf <= center_x <= col.bbox.x1_pdf
                and col.bbox.y0_pdf <= y0 <= col.bbox.y1_pdf
            ):
                return col.id

        # Default to first column
        return columns[0].id if columns else 1

    def _bbox_to_key(self, bbox: BoundingBox | dict) -> str:
        """Create a hashable key from bounding box for lookup"""
        if isinstance(bbox, dict):
            x0 = bbox.get("x0_pdf", bbox.get("x0", 0))
            y0 = bbox.get("y0_pdf", bbox.get("y0", 0))
            x1 = bbox.get("x1_pdf", bbox.get("x1", 0))
            y1 = bbox.get("y1_pdf", bbox.get("y1", 0))
        else:
            x0, y0, x1, y1 = bbox.x0_pdf, bbox.y0_pdf, bbox.x1_pdf, bbox.y1_pdf

        # Round to handle minor VL detection variations
        return f"{round(x0, 1)},{round(y0, 1)},{round(x1, 1)},{round(y1, 1)}"

    def validate_reading_order(
        self, content_items: list[ContentItem], columns: list[Column]
    ) -> list[ContentItem]:
        """
        Validate and potentially re-order content based on geometric analysis.

        This can detect and fix issues like:
        - Content from column 2 appearing before column 1 is complete
        - Out-of-order content within a column
        """
        if len(columns) <= 1:
            return content_items  # No re-ordering needed for single column

        # Group by column and check order
        column_items: dict[int, list[ContentItem]] = {col.id: [] for col in columns}
        for item in content_items:
            col_id = self._find_column_for_bbox(item.bounding_box, columns)
            column_items[col_id].append(item)

        # Validate within each column
        for col_id, items in column_items.items():
            if len(items) < 2:
                continue

            # Check if items are in correct y-order
            y_positions = [(i, items[i].bounding_box.y0_pdf if items[i].bounding_box else 0)
                          for i in range(len(items))]
            sorted_y = sorted(y_positions, key=lambda x: x[1])

            # If not in order, re-order
            original_order = [i for i, _ in y_positions]
            sorted_order = [i for i, _ in sorted_y]

            if original_order != sorted_order:
                column_items[col_id] = [items[i] for i in sorted_order]

        # Rebuild content list with corrected order
        corrected_items = []
        for col in sorted(columns, key=lambda c: c.id):
            corrected_items.extend(column_items[col.id])

        # Update reading_order numbers
        for i, item in enumerate(corrected_items, 1):
            item.reading_order = i

        return corrected_items

    def detect_multi_column_disruption(
        self, table_bbox: BoundingBox, columns: list[Column]
    ) -> dict:
        """
        Detect if a table/content spans multiple document columns.

        This is important for academic papers where tables are full-width
        but text is in columns.

        Returns:
            {
                "spans_multiple_columns": true,
                "columns_affected": [1, 2],
                "disrupts_reading_flow": true
            }
        """
        affected_columns = []
        for col in columns:
            # Check if table overlaps with column horizontally
            if not (table_bbox.x1_pdf < col.bbox.x0_pdf or table_bbox.x0_pdf > col.bbox.x1_pdf):
                affected_columns.append(col.id)

        result = {
            "spans_multiple_columns": len(affected_columns) > 1,
            "columns_affected": affected_columns,
            "disrupts_reading_flow": len(affected_columns) > 1,
        }

        return result
