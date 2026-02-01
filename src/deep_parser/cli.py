"""
CLI entry point using typer.

Commands:
- parse: Parse a document
- batch: Batch process multiple documents
- validate: Validate a parsed result
- info: Show document information
"""

from __future__ import annotations

import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Optional

import typer

from deep_parser.config import setup_logging
from deep_parser.main import DocumentParser

app = typer.Typer(
    name="deep-parser",
    help="Multi-modal document parser for RAG preprocessing",
    add_completion=False,
)

logger = logging.getLogger(__name__)


@app.command()
def parse(
    file_path: Path = typer.Argument(
        ...,
        exists=True,
        help="Path to document file (PDF, PPTX, DOCX, HTML)",
    ),
    output_dir: Path = typer.Option(
        None,
        "--output-dir", "-o",
        help="Output directory (default: ./output)",
    ),
    no_checkpoint: bool = typer.Option(
        False,
        "--no-checkpoint",
        help="Disable checkpointing",
    ),
    force: bool = typer.Option(
        False,
        "--force", "-f",
        help="Force re-processing even if checkpointed",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose", "-v",
        help="Enable verbose logging",
    ),
):
    """
    Parse a document and extract structured content.

    Output is saved as JSON in the output directory.
    """
    # Configure logging - pass level directly
    from deep_parser.config import settings
    log_level = "DEBUG" if verbose else settings.log_level
    setup_logging(log_level)

    output = output_dir or settings.output_dir

    typer.echo(f"Parsing document: {file_path}")
    typer.echo(f"Output directory: {output}")

    try:
        parser = DocumentParser(output_dir=output)

        result = parser.parse_document(
            file_path=file_path,
            use_checkpoint=not no_checkpoint,
            skip_completed=not force,
        )

        # Print summary
        typer.secho("✓ Document parsed successfully", fg=typer.colors.GREEN)
        typer.echo(f"  Pages: {result.document_metadata.total_pages}")
        typer.echo(f"  Sections: {sum(len(p.sections) for p in result.pages)}")

        # Count content types
        content_counts = Counter()
        for page in result.pages:
            for section in page.sections:
                for item in section.content:
                    content_counts[item.type.value] += 1

        for content_type, count in content_counts.most_common():
            typer.echo(f"  {content_type}: {count}")

    except Exception as e:
        typer.secho(f"✗ Failed to parse document: {e}", fg=typer.colors.RED)
        if settings.log_level == "DEBUG":
            raise
        raise typer.Exit(1)


@app.command()
def batch(
    input_dir: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=True,
        help="Directory containing documents to process",
    ),
    output_dir: Path = typer.Option(
        None,
        "--output-dir", "-o",
        help="Output directory",
    ),
    pattern: str = typer.Option(
        "*.pdf",
        "--pattern", "-p",
        help="File pattern to match (default: *.pdf)",
    ),
    recursive: bool = typer.Option(
        False,
        "--recursive", "-r",
        help="Search recursively in subdirectories",
    ),
    max_workers: int = typer.Option(
        1,
        "--max-workers", "-j",
        help="Maximum parallel workers",
    ),
):
    """
    Batch process multiple documents.
    """
    setup_logging()

    output = output_dir or settings.output_dir

    typer.echo(f"Batch processing: {input_dir}")
    typer.echo(f"Pattern: {pattern}")

    # Find files
    if recursive:
        files = list(input_dir.rglob(pattern))
    else:
        files = list(input_dir.glob(pattern))

    if not files:
        typer.echo("No files found matching pattern")
        raise typer.Exit(0)

    typer.echo(f"Found {len(files)} files")

    # Process files
    successful = 0
    failed = 0

    for file_path in files:
        try:
            typer.echo(f"Processing: {file_path.name}")
            parser = DocumentParser(output_dir=output)
            parser.parse_document(file_path)
            successful += 1
        except Exception as e:
            typer.secho(f"  Failed: {e}", fg=typer.colors.RED)
            failed += 1

    typer.secho(f"\n✓ Completed: {successful} successful, {failed} failed", fg=typer.colors.GREEN)


@app.command()
def validate(
    json_path: Path = typer.Argument(
        ...,
        exists=True,
        help="Path to JSON result file",
    ),
):
    """
    Validate a parsed JSON result.
    """
    from deep_parser.models.schema import DocumentResult
    from deep_parser.output.formatter import OutputFormatter
    import json

    typer.echo(f"Validating: {json_path}")

    try:
        with open(json_path) as f:
            data = json.load(f)

        result = DocumentResult(**data)
        formatter = OutputFormatter()

        errors = formatter.validate_output(result)

        if errors:
            typer.secho(f"✗ Validation failed with {len(errors)} errors:", fg=typer.colors.RED)
            for error in errors:
                typer.echo(f"  - {error}")
            raise typer.Exit(1)
        else:
            typer.secho("✓ Validation passed", fg=typer.colors.GREEN)

            # Print summary
            summary = formatter.create_summary(result)
            typer.echo(f"\nDocument: {summary['source_file']}")
            typer.echo(f"Pages: {summary['pages_processed']}/{summary['total_pages']}")
            typer.echo(f"Sections: {summary['total_sections']}")
            typer.echo(f"Content: {summary['content_counts']}")

    except Exception as e:
        typer.secho(f"✗ Validation failed: {e}", fg=typer.colors.RED)
        raise typer.Exit(1)


@app.command()
def info(
    file_path: Path = typer.Argument(
        ...,
        exists=True,
        help="Path to document file",
    ),
):
    """
    Show document information without parsing.
    """
    from deep_parser.core.document_loader import DocumentLoader, check_pdf_encryption

    typer.echo(f"Document info: {file_path}")

    loader = DocumentLoader()

    try:
        doc = loader.load(file_path)

        typer.echo(f"\nFile type: {doc.file_type.value}")
        typer.echo(f"Page count: {doc.page_count}")
        typer.echo(f"Converted from PDF: {doc.converted_from_pdf}")

        metadata = doc.get_metadata()
        if metadata.get("title"):
            typer.echo(f"Title: {metadata['title']}")
        if metadata.get("author"):
            typer.echo(f"Author: {metadata['author']}")

        doc.close()

    except ValueError as e:
        typer.secho(f"✗ {e}", fg=typer.colors.RED)
        raise typer.Exit(1)
    except Exception as e:
        typer.secho(f"✗ Failed to read document: {e}", fg=typer.colors.RED)
        raise typer.Exit(1)


@app.command()
def clear_checkpoint(
    file_path: Path = typer.Argument(
        ...,
        help="Path to document (or --all for all)",
    ),
    all: bool = typer.Option(
        False,
        "--all",
        help="Clear all checkpoints",
    ),
):
    """
    Clear checkpoint data for a document.
    """
    from deep_parser.core.checkpoint import CheckpointManager

    checkpoint_manager = CheckpointManager()

    if all:
        if checkpoint_manager.output_dir.exists():
            shutil.rmtree(checkpoint_manager.output_dir)
        typer.secho("✓ Cleared all checkpoints", fg=typer.colors.GREEN)
    else:
        checkpoint_manager.clear_checkpoints(file_path)
        typer.secho(f"✓ Cleared checkpoints for {file_path}", fg=typer.colors.GREEN)


@app.command()
def version():
    """Show version information"""
    from deep_parser import __version__
    typer.echo(f"deep-parser version {__version__}")


def main():
    """Main entry point"""
    app()


if __name__ == "__main__":
    main()
