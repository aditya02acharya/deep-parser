"""
Storage handler for saving output files.

Handles:
- JSON result writing
- Image file management
- Directory organization
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from deep_parser.models.schema import DocumentResult

logger = logging.getLogger(__name__)


class StorageHandler:
    """
    Handle file storage for parser output.

    Organizes output into:
    - ./output/json/{doc_name}.json
    - ./output/images/{doc_name}/page_{n}_{idx}.png
    """

    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize storage handler.

        Args:
            output_dir: Base output directory
        """
        self.output_dir = Path(output_dir) if output_dir else Path("./output")
        self.json_dir = self.output_dir / "json"
        self.images_dir = self.output_dir / "images"

        # Create directories
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)

    def save_json_result(
        self,
        result: DocumentResult,
        doc_name: str | None = None,
        indent: int = 2,
    ) -> Path:
        """
        Save document result as JSON file.

        Args:
            result: Document result to save
            doc_name: Document name for filename (default from source)
            indent: JSON indentation

        Returns:
            Path to saved file
        """
        # Generate filename
        if doc_name is None:
            doc_name = self._get_doc_name_from_path(result.document_metadata.source_file)

        json_path = self.json_dir / f"{doc_name}.json"

        # Convert to dict and save
        data = result.model_dump(exclude_none=True)

        with open(json_path, "w") as f:
            json.dump(data, f, indent=indent, default=str)

        logger.info(f"Saved JSON result: {json_path}")
        return json_path

    def save_json_string(self, json_str: str, filename: str) -> Path:
        """
        Save JSON string to file.

        Args:
            json_str: JSON content
            filename: Output filename

        Returns:
            Path to saved file
        """
        json_path = self.json_dir / filename

        with open(json_path, "w") as f:
            f.write(json_str)

        return json_path

    def load_json_result(self, file_path: Path | str) -> dict[str, Any]:
        """
        Load JSON result from file.

        Args:
            file_path: Path to JSON file

        Returns:
            Dictionary with document data
        """
        file_path = Path(file_path)

        with open(file_path) as f:
            return json.load(f)

    def save_image(
        self,
        image_bytes: bytes,
        doc_name: str,
        page_number: int,
        image_index: int,
        image_type: str = "png",
    ) -> Path:
        """
        Save an extracted image.

        Args:
            image_bytes: Image data
            doc_name: Document name
            page_number: Page number
            image_index: Image index on page
            image_type: Image file type

        Returns:
            Path to saved image
        """
        # Create doc-specific directory
        doc_dir = self.images_dir / self._sanitize_name(doc_name)
        doc_dir.mkdir(parents=True, exist_ok=True)

        # Generate filename
        filename = f"page_{page_number:04d}_image_{image_index:02d}.{image_type}"
        image_path = doc_dir / filename

        # Save image
        with open(image_path, "wb") as f:
            f.write(image_bytes)

        return image_path

    def get_image_dir(self, doc_name: str) -> Path:
        """
        Get the image directory for a document.

        Args:
            doc_name: Document name

        Returns:
            Path to document's image directory
        """
        return self.images_dir / self._sanitize_name(doc_name)

    def _get_doc_name_from_path(self, file_path: str) -> str:
        """
        Extract document name from file path.

        Args:
            file_path: Source file path

        Returns:
            Sanitized document name
        """
        path = Path(file_path)
        name = path.stem  # Filename without extension
        return self._sanitize_name(name)

    def _sanitize_name(self, name: str) -> str:
        """
        Sanitize name for use as filename/directory.

        Args:
            name: Raw name

        Returns:
            Sanitized name
        """
        # Remove invalid characters
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            name = name.replace(char, "_")

        # Remove leading/trailing dots and spaces
        name = name.strip(". ")

        # Limit length
        if len(name) > 100:
            name = name[:97] + "..."

        return name or "document"

    def create_timestamped_filename(self, base_name: str, extension: str = "json") -> str:
        """
        Create a filename with timestamp.

        Args:
            base_name: Base filename
            extension: File extension

        Returns:
            Timestamped filename
        """
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        return f"{base_name}_{timestamp}.{extension}"

    def save_metadata(
        self,
        metadata: dict[str, Any],
        doc_name: str,
    ) -> Path:
        """
        Save extraction metadata separately.

        Args:
            metadata: Metadata dictionary
            doc_name: Document name

        Returns:
            Path to saved metadata
        """
        metadata_path = self.json_dir / f"{doc_name}_metadata.json"

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        return metadata_path

    def get_output_summary(self) -> dict[str, Any]:
        """
        Get summary of output directory contents.

        Returns:
            Summary with file counts, sizes, etc.
        """
        summary = {
            "json_files": list(self.json_dir.glob("*.json")),
            "json_count": len(list(self.json_dir.glob("*.json"))),
            "image_dirs": [d for d in self.images_dir.iterdir() if d.is_dir()],
            "image_count": sum(
                len(list(d.glob("*")))
                for d in self.images_dir.iterdir()
                if d.is_dir()
            ),
        }

        return summary

    def clear_output(self, doc_name: str | None = None):
        """
        Clear output files.

        Args:
            doc_name: Specific document to clear, or None for all
        """
        if doc_name:
            # Clear specific document
            json_file = self.json_dir / f"{doc_name}.json"
            if json_file.exists():
                json_file.unlink()

            image_dir = self.images_dir / self._sanitize_name(doc_name)
            if image_dir.exists():
                import shutil
                shutil.rmtree(image_dir)
        else:
            # Clear all JSON files
            for json_file in self.json_dir.glob("*.json"):
                json_file.unlink()

            # Clear all image directories
            for image_dir in self.images_dir.iterdir():
                if image_dir.is_dir():
                    import shutil
                    shutil.rmtree(image_dir)

    def archive_old_outputs(self, days: int = 30) -> Path:
        """
        Archive outputs older than specified days.

        Args:
            days: Age threshold in days

        Returns:
            Path to archive directory
        """
        import shutil
        from datetime import timedelta

        archive_dir = self.output_dir / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)

        threshold = datetime.utcnow() - timedelta(days=days)

        # Archive old JSON files
        for json_file in self.json_dir.glob("*.json"):
            if json_file.stat().st_mtime < threshold.timestamp():
                shutil.move(str(json_file), str(archive_dir / json_file.name))

        # Archive old image directories
        for image_dir in self.images_dir.iterdir():
            if image_dir.is_dir() and image_dir.stat().st_mtime < threshold.timestamp():
                shutil.move(str(image_dir), str(archive_dir / image_dir.name))

        return archive_dir

    def get_storage_stats(self) -> dict[str, Any]:
        """
        Get storage statistics.

        Returns:
            Stats on disk usage, file counts, etc.
        """
        def get_dir_size(path: Path) -> int:
            """Get total size of directory in bytes"""
            return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

        return {
            "output_dir": str(self.output_dir),
            "json_dir_size_bytes": get_dir_size(self.json_dir),
            "images_dir_size_bytes": get_dir_size(self.images_dir),
            "total_size_bytes": get_dir_size(self.output_dir),
            "json_file_count": len(list(self.json_dir.glob("*.json"))),
            "image_dir_count": len([d for d in self.images_dir.iterdir() if d.is_dir()]),
        }
