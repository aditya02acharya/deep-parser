"""
Document loader for PDF, PPTX, DOCX, and HTML files.

Strategy: Convert all non-PDF formats to PDF first for unified processing.
This ensures consistent VL-based extraction quality.
"""

import logging
import tempfile
from pathlib import Path
from typing import Literal

from deep_parser.models.schema import FileType

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Load documents from various file formats.

    For quality and consistency, all non-PDF formats are converted to PDF first,
    then processed through the unified VL-first pipeline.
    """

    def load(self, file_path: str | Path) -> "Document":
        """
        Load a document from file.

        Args:
            file_path: Path to the document file

        Returns:
            Document object with pages
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_type = self._detect_file_type(file_path)

        logger.info(f"Loading document: {file_path} (type: {file_type.value})")

        if file_type == FileType.PDF:
            return self._load_pdf(file_path)
        elif file_type == FileType.PPTX:
            return self._load_pptx(file_path)
        elif file_type == FileType.DOCX:
            return self._load_docx(file_path)
        elif file_type == FileType.HTML:
            return self._load_html(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

    def _detect_file_type(self, file_path: Path) -> FileType:
        """Detect file type from extension"""
        ext = file_path.suffix.lower()

        type_map = {
            ".pdf": FileType.PDF,
            ".pptx": FileType.PPTX,
            ".docx": FileType.DOCX,
            ".html": FileType.HTML,
            ".htm": FileType.HTML,
        }

        file_type = type_map.get(ext)
        if file_type is None:
            raise ValueError(f"Unknown file extension: {ext}")

        return file_type

    def _load_pdf(self, file_path: Path) -> "Document":
        """Load PDF directly"""
        import fitz  # PyMuPDF

        doc = fitz.open(str(file_path))

        # Check for encryption
        if doc.is_encrypted:
            doc.close()
            raise ValueError(f"PDF is encrypted and cannot be processed: {file_path}")

        return Document(
            path=file_path,
            file_type=FileType.PDF,
            fitz_doc=doc,
            page_count=len(doc),
        )

    def _load_pptx(self, file_path: Path) -> "Document":
        """
        Load PowerPoint presentation.

        Strategy: Convert to PDF for unified processing.
        """
        # Try to convert using LibreOffice or similar
        pdf_path = self._convert_to_pdf(file_path, FileType.PPTX)

        # Load the converted PDF
        import fitz
        doc = fitz.open(str(pdf_path))

        return Document(
            path=file_path,
            file_type=FileType.PPTX,
            fitz_doc=doc,
            page_count=len(doc),
            converted_from_pdf=True,
        )

    def _load_docx(self, file_path: Path) -> "Document":
        """
        Load Word document.

        Strategy: Convert to PDF for unified processing.
        """
        pdf_path = self._convert_to_pdf(file_path, FileType.DOCX)

        import fitz
        doc = fitz.open(str(pdf_path))

        return Document(
            path=file_path,
            file_type=FileType.DOCX,
            fitz_doc=doc,
            page_count=len(doc),
            converted_from_pdf=True,
        )

    def _load_html(self, file_path: Path) -> "Document":
        """
        Load HTML document.

        Strategy: Convert to PDF for unified processing.
        """
        pdf_path = self._convert_to_pdf(file_path, FileType.HTML)

        import fitz
        doc = fitz.open(str(pdf_path))

        return Document(
            path=file_path,
            file_type=FileType.HTML,
            fitz_doc=doc,
            page_count=len(doc),
            converted_from_pdf=True,
        )

    def _convert_to_pdf(self, file_path: Path, source_type: FileType) -> Path:
        """
        Convert document to PDF.

        For HTML files: Uses weasyprint (Python library, no external dependencies).
        For PPTX/DOCX: Requires LibreOffice or similar external tool.

        Args:
            file_path: Source file path
            source_type: Type of source file

        Returns:
            Path to converted PDF file (in temp directory)
        """
        output_path = Path(tempfile.gettempdir()) / f"{file_path.stem}_converted.pdf"

        if source_type == FileType.HTML:
            return self._convert_html_to_pdf(file_path, output_path)
        else:
            return self._convert_office_to_pdf(file_path, source_type, output_path)

    def _convert_html_to_pdf(self, html_path: Path, output_path: Path) -> Path:
        """
        Convert HTML to PDF using weasyprint.

        WeasyPrint is a Python library that renders HTML/CSS to PDF.
        It supports CSS3, handles layouts well, and has no external dependencies.
        """
        try:
            import weasyprint
        except ImportError:
            raise ImportError(
                "weasyprint is required for HTML conversion. "
                "Install it with: pip install weasyprint"
            )

        logger.info(f"Converting HTML to PDF: {html_path}")

        # Read HTML content
        with open(html_path, encoding="utf-8") as f:
            html_content = f.read()

        # Convert to PDF
        weasyprint.HTML(string=html_content, base_url=str(html_path.parent)).write_pdf(output_path)

        logger.info(f"HTML converted to PDF: {output_path}")
        return output_path

    def _convert_office_to_pdf(
        self, file_path: Path, source_type: FileType, output_path: Path
    ) -> Path:
        """
        Convert Office document (PPTX/DOCX) to PDF.

        Requires LibreOffice (or compatible fork like LibreOfficePortable).

        LibreOffice must be installed and available in PATH, or specify via
        LIBREOFFICE_PATH environment variable.
        """
        import shutil
        import subprocess

        # Check for LibreOffice executable
        libreoffice_path = self._find_libreoffice()

        if libreoffice_path is None:
            raise RuntimeError(
                f"LibreOffice not found. PDF conversion for {source_type.value} "
                "requires LibreOffice to be installed. "
                "Install from https://www.libreoffice.org/ or set LIBREOFFICE_PATH environment variable."
            )

        logger.info(f"Converting {source_type.value} to PDF using LibreOffice: {file_path}")

        try:
            # LibreOffice converts to its working directory, so we need to:
            # 1. Copy file to temp directory
            # 2. Run conversion
            # 3. Move result to desired location

            temp_dir = Path(tempfile.gettempdir()) / "deep_parser_conversion"
            temp_dir.mkdir(exist_ok=True)

            temp_file = temp_dir / file_path.name
            shutil.copy2(file_path, temp_file)

            # Run LibreOffice in headless mode
            result = subprocess.run(
                [
                    str(libreoffice_path),
                    "--headless",
                    "--convert-to", "pdf",
                    "--outdir", str(temp_dir),
                    str(temp_file),
                ],
                capture_output=True,
                text=True,
                timeout=60,  # LibreOffice can be slow
            )

            if result.returncode != 0:
                raise RuntimeError(f"LibreOffice conversion failed: {result.stderr}")

            # Find the generated PDF
            converted_pdf = temp_dir / f"{temp_file.stem}.pdf"

            if not converted_pdf.exists():
                raise RuntimeError(f"LibreOffice did not produce expected PDF output")

            # Move to desired location
            shutil.move(str(converted_pdf), str(output_path))

            # Cleanup
            temp_file.unlink(missing_ok=True)

            logger.info(f"{source_type.value} converted to PDF: {output_path}")
            return output_path

        except subprocess.TimeoutExpired:
            raise RuntimeError(f"LibreOffice conversion timed out for {file_path}")

        except Exception as e:
            raise RuntimeError(f"Failed to convert {source_type.value} to PDF: {e}")

    def _find_libreoffice(self) -> Path | None:
        """
        Find LibreOffice executable.

        Checks:
        1. LIBREOFFICE_PATH environment variable
        2. PATH for 'libreoffice' or 'soffice' commands
        3. Common installation paths on Windows/macOS/Linux

        Returns:
            Path to LibreOffice executable, or None if not found
        """
        import os
        import platform
        import shutil

        # Check environment variable first
        env_path = os.environ.get("LIBREOFFICE_PATH")
        if env_path:
            path = Path(env_path)
            if path.exists():
                return path

        # Check PATH
        commands = ["libreoffice", "soffice"]
        for cmd in commands:
            path = shutil.which(cmd)
            if path:
                return Path(path)

        # Check common installation paths
        system = platform.system()

        if system == "Windows":
            common_paths = [
                Path("C:/Program Files/LibreOffice/program/soffice.exe"),
                Path("C:/Program Files (x86)/LibreOffice/program/soffice.exe"),
                Path("C:/Program Files/LibreOfficePortable/soffice.exe"),
            ]
        elif system == "Darwin":  # macOS
            common_paths = [
                Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"),
            ]
        else:  # Linux
            common_paths = [
                Path("/usr/bin/libreoffice"),
                Path("/usr/bin/soffice"),
                Path("/opt/libreoffice/program/soffice"),
            ]

        for path in common_paths:
            if path.exists():
                return path

        return None


class Document:
    """
    Wrapper for loaded document.

    Provides access to pages and metadata.
    """

    def __init__(
        self,
        path: Path,
        file_type: FileType,
        fitz_doc,
        page_count: int,
        converted_from_pdf: bool = False,
    ):
        self.path = path
        self.file_type = file_type
        self._fitz_doc = fitz_doc
        self.page_count = page_count
        self.converted_from_pdf = converted_from_pdf

    @property
    def pages(self):
        """Get page iterator"""
        return self._fitz_doc.pages()

    def get_page(self, page_num: int):
        """Get specific page (0-indexed)"""
        return self._fitz_doc[page_num]

    def get_metadata(self) -> dict:
        """Get document metadata"""
        metadata = {
            "source_file": str(self.path),
            "file_type": self.file_type.value,
            "total_pages": self.page_count,
        }

        # Try to get PDF metadata
        pdf_meta = self._fitz_doc.metadata
        if pdf_meta:
            metadata["title"] = pdf_meta.get("title")
            metadata["author"] = pdf_meta.get("author")
            metadata["subject"] = pdf_meta.get("subject")
            metadata["keywords"] = pdf_meta.get("keywords")
            metadata["creator"] = pdf_meta.get("creator")
            metadata["producer"] = pdf_meta.get("producer")

        return metadata

    def close(self):
        """Close the document"""
        if self._fitz_doc:
            self._fitz_doc.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def check_pdf_encryption(file_path: str | Path) -> bool:
    """
    Check if a PDF is encrypted.

    Args:
        file_path: Path to PDF file

    Returns:
        True if PDF is encrypted
    """
    import fitz

    doc = fitz.open(str(file_path))
    is_encrypted = doc.is_encrypted
    doc.close()

    return is_encrypted


def is_pdf_searchable(page) -> bool:
    """
    Check if a PDF page has extractable text.

    Args:
        page: PyMuPDF page object

    Returns:
        True if page has extractable text
    """
    MIN_TEXT_THRESHOLD = 10  # Minimum characters to consider page searchable
    text = page.get_text("text").strip()
    return len(text) >= MIN_TEXT_THRESHOLD
