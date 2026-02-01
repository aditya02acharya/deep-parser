# Deep Parser

A high-quality multi-modal document parser for RAG preprocessing.

## Overview

Deep Parser extracts structured JSON from PDF, PPT, Word, and HTML documents using a VL-first approach:

- **Qwen3 VL** for vision tasks (page classification, table extraction, image analysis)
- **AWS Bedrock Claude** for text-only tasks (language detection, validation)
- **Dual coordinate system** for bounding boxes (PDF points + normalized)
- **Reading order preservation** for multi-column documents
- **Checkpoint/resume** for batch processing resilience

## Key Features

### VL-First Architecture
- Every page is classified by the VL model **before** extraction begins
- Extraction strategy is chosen based on page complexity
- Handles complex edge cases: multi-level headers, merged cells, rotated text

### Bounding Box System
```python
class BoundingBox:
    # PDF Point coordinates (PRIMARY for extraction)
    x0_pdf, y0_pdf, x1_pdf, y1_pdf: float

    # Normalized coordinates (0.0-1.0) for compatibility
    x0_norm, y0_norm, x1_norm, y1_norm: float

    # Page reference
    page_width, page_height: float
    page_rotation: int
```

### Table Extraction
All edge cases handled:
- Headers in first row
- Headers in first column (stub headers)
- Multi-level headers
- Merged cells (rowspan/colspan)
- Tables spanning multiple columns
- Rotated text
- Landscape tables in portrait docs
- Cross-page table continuation

## Installation

```bash
# Using uv (recommended)
pip install uv
uv pip install -e .

# Or with pip
pip install -e .
```

## Configuration

Set environment variables:

```bash
# Qwen VL
export QWEN_VL_ENDPOINT=http://localhost:8000/v1/chat/completions
export QWEN_VL_MODEL=qwen-vl-7b-chat

# AWS Bedrock
export AWS_REGION=us-east-1
export AWS_PROFILE=default
export BEDROCK_MODEL_ID=us.anthropic.claude-3-5-haiku-20241022-v1:0

# Output
export OUTPUT_DIR=./output
export IMAGE_STORAGE_DIR=./output/images
```

## Usage

### CLI

```bash
# Parse a document
deep-parser parse document.pdf

# Parse with output directory
deep-parser parse document.pdf -o ./results

# Force re-processing (skip checkpoint)
deep-parser parse document.pdf --force

# Batch process
deep-parser batch ./documents --pattern "*.pdf" -j 4

# Validate result
deep-parser validate output/document.json

# Show document info
deep-parser info document.pdf

# Clear checkpoints
deep-parser clear-checkpoint document.pdf
```

### Python API

```python
from deep_parser import parse_document

result = parse_document("document.pdf")

# Access structured data
for page in result.pages:
    for section in page.sections:
        for item in section.content:
            if item.type == "table":
                print(item.data.rows)
```

### Spark UDF

```python
from pyspark.sql import SparkSession
from deep_parser import parse_document

def parse_udf(file_path: str) -> str:
    result = parse_document(file_path)
    return result.model_dump_json()

spark.udf.register("parse_doc", parse_udf, "string")
```

## Output Schema

```json
{
  "document_metadata": {
    "source_file": "document.pdf",
    "file_type": "pdf",
    "total_pages": 10,
    "created_at": "2024-01-30T12:00:00Z",
    "title": "Document Title",
    "author": "Author Name",
    "language": "en"
  },
  "pages": [
    {
      "page_number": 1,
      "page_metadata": {
        "dimensions_pdf_points": {"width": 612, "height": 792},
        "rotation": 0,
        "is_blank": false,
        "is_image_based": false
      },
      "sections": [
        {
          "header": "Introduction",
          "level": 1,
          "hierarchy_path": ["Introduction"],
          "content": [
            {
              "type": "text",
              "reading_order": 1,
              "bounding_box": {
                "pdf_points": {"x0": 72, "y0": 100, "x1": 540, "y1": 200},
                "normalized": {"x0": 0.1, "y0": 0.12, "x1": 0.9, "y1": 0.25}
              },
              "quality": {
                "confidence": 0.95,
                "extraction_method": "vl",
                "validated": true
              },
              "data": {
                "text": "This is the introduction text..."
              }
            }
          ]
        }
      ],
      "artifacts": []
    }
  ]
}
```

## Architecture

```
Input → Type Detection → Preprocessing → VL Page Classifier → Content Extraction → Post-Processing → JSON Output
         (PDF/PPT/          (Convert to     (Qwen VL)       (Strategy based      (Table stitch,
          DOCX/HTML)         PDF/Images)                      on classification)   Validation)
```

### Extraction Strategies

| Page Type | Strategy |
|-----------|----------|
| simple_text | traditional_simple (PyMuPDF) |
| complex_layout | vl_full (Qwen VL) |
| table_dominant | hybrid_tables (VL for tables) |
| image_dominant | hybrid_images (VL for images) |

## Project Structure

```
deep_parser/
├── src/deep_parser/
│   ├── core/           # Extraction components
│   ├── llm/            # LLM clients (Qwen VL, Bedrock)
│   ├── models/         # Pydantic models and prompts
│   ├── utils/          # Bounding box, reading order
│   ├── output/         # Formatting and storage
│   ├── config.py       # Settings
│   ├── main.py         # Orchestration
│   └── cli.py          # Entry point
├── tests/
├── examples/
└── pyproject.toml
```

## License

MIT
