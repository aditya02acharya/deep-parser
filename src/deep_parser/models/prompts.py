"""
VL (Vision-Language) prompts for document classification and extraction.

These prompts are designed for Qwen3 VL model (7B/14B) with FOCUSED single-task prompts.
Each prompt does ONE thing well for better accuracy on small models.

2026 Updates:
- Focused single-purpose prompts for small parameter models
- Multi-step pipeline that chains focused prompts
- Simple JSON outputs for reliable parsing
- Hybrid approach: Reasoning model for classification, Instruct model for extraction
"""

from deep_parser.models.schema import PageType, ContentType, LayoutComplexity


# ============================================================================
# Hybrid Approach: Reasoning Model Classification (Single Call)
# ============================================================================

# Simple classification prompt for reasoning model - does initial analysis
# This is the ONLY task for the reasoning model
REASONING_CLASSIFICATION_PROMPT = """Analyze this document page and provide a structured analysis.

Return ONLY JSON:
{
  "page_type": "simple_text|complex_layout|table_dominant|image_dominant|mixed|blank",
  "is_image_based": false,
  "layout_complexity": "simple|moderate|complex",
  "column_count": 1,
  "has_tables": true,
  "has_images": false,
  "confidence": 0.95
}

This analysis guides subsequent extraction steps. Keep it simple and accurate.
Return ONLY the JSON."""


# ============================================================================
# STEP 1: Page Type Detection (Single Purpose) - For instruct model extraction
# ============================================================================

PAGE_TYPE_DETECTION_PROMPT = """Look at this document page and identify its type.

Return ONLY JSON:
{
  "page_type": "simple_text|complex_layout|table_dominant|image_dominant|mixed|blank",
  "is_image_based": false,
  "confidence": 0.95
}

Types:
- simple_text: Plain text, single column, no tables
- complex_layout: Multi-column or complex arrangement
- table_dominant: Main content is tables
- image_dominant: Main content is images/charts
- mixed: Combination of types
- blank: Empty or nearly empty

Be concise. Return ONLY the JSON."""

# ============================================================================
# STEP 2: Column/Layout Detection (Single Purpose)
# ============================================================================

COLUMN_DETECTION_PROMPT = """Count the columns and describe the layout of this page.

Return ONLY JSON:
{
  "column_count": 2,
  "columns": [
    {"id": 1, "x0": 0.0, "y0": 0.0, "x1": 0.5, "y1": 1.0},
    {"id": 2, "x0": 0.5, "y0": 0.0, "x1": 1.0, "y1": 1.0}
  ],
  "layout_complexity": "simple|moderate|complex"
}

All coordinates are NORMALIZED (0.0 to 1.0).
x0,y0 = top-left, x1,y1 = bottom-right.

Return ONLY the JSON."""

# ============================================================================
# STEP 3: Table Detection Only (Single Purpose)
# ============================================================================

TABLE_DETECTION_PROMPT = """Find ALL tables on this page.

For each table, provide:
- Bounding box (normalized coordinates)
- Approximate row count
- Approximate column count
- Whether it has headers in first row
- Whether headers are in first column (stub headers)
- Whether there are merged cells

Return ONLY JSON:
{
  "tables": [
    {
      "bbox": [x0, y0, x1, y1],
      "approx_rows": 5,
      "approx_cols": 3,
      "has_header_row": true,
      "has_header_column": false,
      "has_merged_cells": false,
      "is_truncated": false
    }
  ]
}

If no tables found, return {"tables": []}.
Return ONLY the JSON."""

# ============================================================================
# STEP 4: Reading Order Detection (Single Purpose)
# ============================================================================

READING_ORDER_DETECTION_PROMPT = """Determine the reading order for content on this page.

IMPORTANT: For multi-column layouts:
- Read the ENTIRE first column (top to bottom)
- Then the ENTIRE second column (top to bottom)
- Do NOT read across columns at the same level!

Return ONLY JSON:
{
  "reading_order": [
    {"id": 1, "column_id": 1, "bbox": [x0, y0, x1, y1], "type": "text", "preview": "first words"},
    {"id": 2, "column_id": 1, "bbox": [x0, y0, x1, y1], "type": "text", "preview": "next item"}
  ]
}

All coordinates are NORMALIZED (0.0 to 1.0).
Return ONLY the JSON."""

# ============================================================================
# STEP 5: Artifact Detection Only (Single Purpose)
# ============================================================================

ARTIFACT_DETECTION_PROMPT = """Identify page artifacts to exclude: headers, footers, page numbers, watermarks.

Return ONLY JSON:
{
  "artifacts": [
    {"type": "header|footer|page_number|watermark", "bbox": [x0, y0, x1, y1], "text": "content"}
  ]
}

If no artifacts, return {"artifacts": []}.
Coordinates are NORMALIZED (0.0 to 1.0).
Return ONLY the JSON."""

# ============================================================================
# STEP 6: Header/Section Detection (Single Purpose)
# ============================================================================

HEADER_DETECTION_PROMPT = """Find ALL section headers on this page.

For each header:
- Extract exact text
- Determine level (1=top, 2=subsection, 3=sub-subsection)
- Provide bounding box

Return ONLY JSON:
{
  "headers": [
    {"text": "Introduction", "level": 1, "bbox": [x0, y0, x1, y1]}
  ]
}

Level clues:
- Font size (larger = higher level)
- Bold (often headers)
- Numbering (1., 1.1., 1.1.1.)

Coordinates are NORMALIZED (0.0 to 1.0).
Return ONLY the JSON."""

# ============================================================================
# STEP 7: Image Detection Only (Single Purpose)
# ============================================================================

IMAGE_DETECTION_PROMPT = """Find ALL images, charts, diagrams, logos on this page.

For each:
- Provide bounding box
- Identify type: chart, diagram, logo, photo, screenshot
- Note if it has a caption

Return ONLY JSON:
{
  "images": [
    {"bbox": [x0, y0, x1, y1], "type": "chart|diagram|logo|photo|screenshot", "has_caption": false}
  ]
}

If no images, return {"images": []}.
Coordinates are NORMALIZED (0.0 to 1.0).
Return ONLY the JSON."""

# ============================================================================
# STEP 8: Extraction Strategy Selection (Single Purpose)
# ============================================================================

STRATEGY_SELECTION_PROMPT = """Based on the page analysis, select the best extraction strategy.

Page analysis:
- Page type: {page_type}
- Has tables: {has_tables}
- Has images: {has_images}
- Layout complexity: {complexity}

Return ONLY JSON:
{
  "extraction_strategy": "traditional_simple|vl_full|hybrid_tables|hybrid_images",
  "reasoning": "brief explanation"
}

Strategies:
- traditional_simple: Only for simple text pages
- vl_full: For complex layouts or image-based PDFs
- hybrid_tables: Use VL for tables, traditional for text
- hybrid_images: Use VL for images, traditional for text

Return ONLY the JSON."""

# ============================================================================
# TABLE EXTRACTION (Already Focused - Keep as is)
# ============================================================================

TABLE_EXTRACTION_PROMPT = """Extract this table completely.

Focus ONLY on the table in this image.

Return ONLY JSON:
{
  "rows": [
    ["Header1", "Header2", "Header3"],
    ["cell1", "cell2", "cell3"]
  ],
  "header_rows": [0],
  "header_columns": [],
  "merged_cells": [[row_start, row_end, col_start, col_end]],
  "structure_description": "brief description"
}

Rules:
- Extract EXACT text (no editing)
- Use "" for empty cells
- For merged cells, only populate top-left cell
- header_rows: which row indices are headers
- header_columns: which column indices are headers (if first column is row headers)

Return ONLY the JSON."""

# ============================================================================
# IMAGE DESCRIPTION (Already Focused - Keep as is)
# ============================================================================

IMAGE_DESCRIPTION_PROMPT = """Describe this image briefly.

Return ONLY JSON:
{
  "image_type": "chart|diagram|logo|photo|screenshot",
  "description": "what it shows",
  "text_content": ["visible text"],
  "caption": "caption if present"
}

Return ONLY the JSON."""

# ============================================================================
# OCR FOR IMAGE-BASED PDFs (Focused)
# ============================================================================

OCR_PROMPT = """Extract ALL text from this image.

Return ONLY JSON:
{
  "text": "all text content in reading order",
  "confidence": 0.95
}

Maintain reading order (top-to-bottom, left-to-right).
If there are multiple columns, read each column completely before moving to the next.
Return ONLY the JSON."""

# ============================================================================
# CROSS-PAGE TABLE VALIDATION (Focused)
# ============================================================================

CROSS_PAGE_TABLE_VALIDATION_PROMPT = """Do these two tables appear to be continuations of the same table?

IMPORTANT: Tables spanning pages may or may NOT repeat headers on continuation pages. Check both scenarios.

Table 1 (page {page1}):
{table1_info}

Table 2 (page {page2}):
{table2_info}

Consider BOTH cases:
1. Header repeat: Table 2 starts with the same header row as Table 1
2. No header repeat: Table 2 starts directly with data rows (headers only on Table 1)

For case 2 (no header repeat), check if:
- First row of Table 2 looks like data (not headers)
- Column count matches
- Data types are consistent (e.g., numbers in number columns)
- Semantic continuity (table continues logically)

Return ONLY JSON:
{{
  "is_same_table": true/false,
  "confidence": 0.95,
  "reasoning": "brief explanation",
  "headers_repeated": true/false
}}

Return ONLY the JSON."""


# ============================================================================
# Helper functions to get prompts
# ============================================================================

def get_page_classification_prompt() -> str:
    """Get the page classification prompt (DEPRECATED - use focused prompts)"""
    return PAGE_TYPE_DETECTION_PROMPT


def get_table_detection_prompt() -> str:
    """Get focused table detection prompt"""
    return TABLE_DETECTION_PROMPT


def get_reading_order_detection_prompt() -> str:
    """Get the focused reading order detection prompt"""
    return READING_ORDER_DETECTION_PROMPT


def get_reading_order_prompt() -> str:
    """Get the reading order determination prompt"""
    return READING_ORDER_DETECTION_PROMPT


def get_image_description_prompt() -> str:
    """Get the image description prompt"""
    return IMAGE_DESCRIPTION_PROMPT


def get_artifact_detection_prompt() -> str:
    """Get the artifact detection prompt"""
    return ARTIFACT_DETECTION_PROMPT


def get_section_hierarchy_prompt() -> str:
    """Get the section hierarchy prompt"""
    return HEADER_DETECTION_PROMPT


def get_ocr_prompt() -> str:
    """Get the OCR prompt for image-based PDFs"""
    return OCR_PROMPT


def get_cross_page_table_validation_prompt(
    page1: int,
    table1: dict,
    page2: int,
    table2: dict,
) -> str:
    """
    Get the cross-page table validation prompt with actual table data.

    Args:
        page1: First table's page number
        table1: Table data dict with keys: headers (list), rows (list of lists), row_count, col_count
        page2: Second table's page number
        table2: Table data dict with keys: headers (list), rows (list of lists), row_count, col_count

    Returns:
        Formatted prompt for table validation
    """
    def _format_table_info(table: dict) -> str:
        """Format table info for the prompt"""
        headers = table.get("headers", [])
        rows = table.get("rows", [])
        row_count = table.get("row_count", len(rows))
        col_count = table.get("col_count", len(headers) if headers else 0)

        # Get first few rows as preview
        preview_rows = rows[:3] if len(rows) > 3 else rows

        parts = [
            f"- Rows: {row_count}",
            f"- Columns: {col_count}",
        ]

        if headers:
            parts.append(f"- Headers: {headers}")

        if preview_rows:
            parts.append(f"- First few rows: {preview_rows}")

        return "\n".join(parts)

    table1_info = _format_table_info(table1)
    table2_info = _format_table_info(table2)

    return CROSS_PAGE_TABLE_VALIDATION_PROMPT.format(
        page1=page1,
        table1_info=table1_info,
        page2=page2,
        table2_info=table2_info,
    )


# ============================================================================
# 2026: New focused prompts (replaces complex thinking prompts)
# ============================================================================

def get_page_type_prompt() -> str:
    """Get focused page type detection prompt"""
    return PAGE_TYPE_DETECTION_PROMPT


def get_column_detection_prompt() -> str:
    """Get focused column/layout detection prompt"""
    return COLUMN_DETECTION_PROMPT


def get_table_detection_prompt() -> str:
    """Get focused table detection prompt"""
    return TABLE_DETECTION_PROMPT


def get_header_detection_prompt() -> str:
    """Get focused header/section detection prompt"""
    return HEADER_DETECTION_PROMPT


def get_image_detection_prompt() -> str:
    """Get focused image detection prompt"""
    return IMAGE_DETECTION_PROMPT


def get_strategy_selection_prompt(
    page_type: str,
    has_tables: bool,
    has_images: bool,
    complexity: str,
) -> str:
    """Get focused strategy selection prompt with context"""
    return STRATEGY_SELECTION_PROMPT.format(
        page_type=page_type,
        has_tables=str(has_tables),
        has_images=str(has_images),
        complexity=complexity,
    )


def get_reasoning_classification_prompt() -> str:
    """Get simple classification prompt for reasoning model (hybrid approach)"""
    return REASONING_CLASSIFICATION_PROMPT


# ============================================================================
# Legacy thinking prompts (kept for compatibility but not recommended)
# ============================================================================

def get_thinking_page_classification_prompt() -> str:
    """Get the thinking page classification prompt (DEPRECATED)"""
    return PAGE_TYPE_DETECTION_PROMPT


def get_multistage_classification_prompt() -> str:
    """Get the multi-stage classification prompt (DEPRECATED)"""
    return PAGE_TYPE_DETECTION_PROMPT


def get_iterative_bbox_refinement_prompt(x0: float, y0: float, x1: float, y1: float) -> str:
    """Get the iterative bbox refinement prompt"""
    return f"""Refine this table bounding box.

Current approximate bbox: [{x0}, {y0}, {x1}, {y1}] (normalized)

Look at the cropped table region and provide the EXACT table boundaries:
- Include all cell borders
- Exclude surrounding whitespace

Return ONLY JSON:
{{
  "refined_bbox": [new_x0, new_y0, new_x1, new_y1],
  "reasoning": "why adjustment was made"
}}

Return ONLY the JSON."""


def get_cross_page_context_prompt(
    page_num: int,
    previous_summary: str,
    active_sections: list[str],
    active_tables: list[str],
) -> str:
    """Get cross-page context prompt (DEPRECATED - use focused pipeline)"""
    return f"""Previous page summary: {previous_summary}

Continue parsing page {page_num}.

Return ONLY JSON:
{{
  "continuing_sections": ["section names"],
  "new_sections": ["new section names"]
}}

Return ONLY the JSON."""
