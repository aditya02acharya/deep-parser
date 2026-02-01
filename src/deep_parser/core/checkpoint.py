"""
Checkpoint manager for batch processing resilience.

Saves progress after each page:
- Page classifications cached
- Partial results saved
- On restart, skip completed pages
"""

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Save and load progress for long-running batch jobs.

    Enables resuming from failures without reprocessing all pages.
    """

    def __init__(self, output_dir: Path | str = Path("./output/.checkpoint")):
        """
        Initialize checkpoint manager.

        Args:
            output_dir: Directory for checkpoint files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _get_doc_hash(self, file_path: str | Path) -> str:
        """Get hash of document for checkpoint directory naming"""
        file_path = Path(file_path)

        # Use file path and modification time for hash
        stat = file_path.stat()
        hash_input = f"{file_path}_{stat.st_size}_{stat.st_mtime}"

        return hashlib.md5(hash_input.encode()).hexdigest()[:16]

    def _get_checkpoint_dir(self, file_path: str | Path) -> Path:
        """Get checkpoint directory for a specific document"""
        doc_hash = self._get_doc_hash(file_path)
        return self.output_dir / doc_hash

    def save_checkpoint(
        self,
        file_path: str | Path,
        page_num: int,
        result: dict[str, Any],
    ) -> Path:
        """
        Save checkpoint for a processed page.

        Args:
            file_path: Source document path
            page_num: Page number (1-indexed)
            result: Page processing result to save

        Returns:
            Path to checkpoint file
        """
        checkpoint_dir = self._get_checkpoint_dir(file_path)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_file = checkpoint_dir / f"page_{page_num:04d}.json"

        # Add metadata
        checkpoint_data = {
            "page_number": page_num,
            "timestamp": datetime.utcnow().isoformat(),
            "result": result,
        }

        with open(checkpoint_file, "w") as f:
            json.dump(checkpoint_data, f, indent=2, default=str)

        logger.debug(f"Saved checkpoint: {checkpoint_file}")
        return checkpoint_file

    def load_checkpoint(
        self,
        file_path: str | Path,
        page_num: int,
    ) -> Optional[dict[str, Any]]:
        """
        Load checkpoint for a page.

        Args:
            file_path: Source document path
            page_num: Page number (1-indexed)

        Returns:
            Checkpoint data if exists, None otherwise
        """
        checkpoint_dir = self._get_checkpoint_dir(file_path)
        checkpoint_file = checkpoint_dir / f"page_{page_num:04d}.json"

        if not checkpoint_file.exists():
            return None

        try:
            with open(checkpoint_file) as f:
                data = json.load(f)

            logger.debug(f"Loaded checkpoint: {checkpoint_file}")
            return data.get("result")

        except Exception as e:
            logger.warning(f"Failed to load checkpoint {checkpoint_file}: {e}")
            return None

    def get_completed_pages(self, file_path: str | Path) -> set[int]:
        """
        Get set of completed page numbers.

        Args:
            file_path: Source document path

        Returns:
            Set of completed page numbers
        """
        checkpoint_dir = self._get_checkpoint_dir(file_path)

        if not checkpoint_dir.exists():
            return set()

        completed = set()

        for checkpoint_file in checkpoint_dir.glob("page_*.json"):
            try:
                # Extract page number from filename
                page_num = int(checkpoint_file.stem.split("_")[1])
                completed.add(page_num)
            except (ValueError, IndexError):
                continue

        return completed

    def save_classification_cache(
        self,
        file_path: str | Path,
        page_num: int,
        classification: dict,
    ):
        """
        Save page classification to cache.

        Separate cache for classifications which are reusable.

        Args:
            file_path: Source document path
            page_num: Page number
            classification: Classification result
        """
        cache_dir = self._get_checkpoint_dir(file_path) / "classifications"
        cache_dir.mkdir(parents=True, exist_ok=True)

        cache_file = cache_dir / f"page_{page_num:04d}.json"

        with open(cache_file, "w") as f:
            json.dump({
                "page_number": page_num,
                "timestamp": datetime.utcnow().isoformat(),
                "classification": classification,
            }, f, indent=2, default=str)

    def load_classification_cache(
        self,
        file_path: str | Path,
        page_num: int,
    ) -> Optional[dict]:
        """
        Load cached page classification.

        Args:
            file_path: Source document path
            page_num: Page number

        Returns:
            Cached classification if exists
        """
        cache_dir = self._get_checkpoint_dir(file_path) / "classifications"
        cache_file = cache_dir / f"page_{page_num:04d}.json"

        if not cache_file.exists():
            return None

        try:
            with open(cache_file) as f:
                data = json.load(f)
            return data.get("classification")
        except Exception as e:
            logger.warning(f"Failed to load classification cache: {e}")
            return None

    def clear_checkpoints(self, file_path: str | Path):
        """
        Clear all checkpoints for a document.

        Args:
            file_path: Source document path
        """
        import shutil

        checkpoint_dir = self._get_checkpoint_dir(file_path)

        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)
            logger.info(f"Cleared checkpoints for {file_path}")

    def save_progress(
        self,
        file_path: str | Path,
        total_pages: int,
        completed_pages: set[int],
        current_page: int | None = None,
    ):
        """
        Save overall progress for a document.

        Args:
            file_path: Source document path
            total_pages: Total number of pages
            completed_pages: Set of completed page numbers
            current_page: Currently processing page (if any)
        """
        checkpoint_dir = self._get_checkpoint_dir(file_path)

        progress_file = checkpoint_dir / "progress.json"

        progress_data = {
            "total_pages": total_pages,
            "completed_pages": sorted(completed_pages),
            "completed_count": len(completed_pages),
            "current_page": current_page,
            "last_updated": datetime.utcnow().isoformat(),
        }

        with open(progress_file, "w") as f:
            json.dump(progress_data, f, indent=2)

    def load_progress(self, file_path: str | Path) -> Optional[dict]:
        """
        Load progress for a document.

        Args:
            file_path: Source document path

        Returns:
            Progress data if exists
        """
        checkpoint_dir = self._get_checkpoint_dir(file_path)
        progress_file = checkpoint_dir / "progress.json"

        if not progress_file.exists():
            return None

        try:
            with open(progress_file) as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load progress: {e}")
            return None

    def is_complete(self, file_path: str | Path, total_pages: int) -> bool:
        """
        Check if all pages have been processed.

        Args:
            file_path: Source document path
            total_pages: Total number of pages

        Returns:
            True if all pages completed
        """
        completed = self.get_completed_pages(file_path)
        return len(completed) >= total_pages

    def get_resume_page(
        self,
        file_path: str | Path,
        total_pages: int,
    ) -> int:
        """
        Get the page number to resume from.

        Args:
            file_path: Source document path
            total_pages: Total number of pages

        Returns:
            Page number to resume from (1-indexed), or 1 if no progress
        """
        completed = self.get_completed_pages(file_path)

        if not completed:
            return 1

        # Find first incomplete page
        for page_num in range(1, total_pages + 1):
            if page_num not in completed:
                return page_num

        # All pages completed
        return total_pages + 1

    def save_error(
        self,
        file_path: str | Path,
        page_num: int,
        error: Exception,
    ):
        """
        Save error information for debugging.

        Args:
            file_path: Source document path
            page_num: Page number where error occurred
            error: Exception object
        """
        checkpoint_dir = self._get_checkpoint_dir(file_path)
        error_dir = checkpoint_dir / "errors"
        error_dir.mkdir(parents=True, exist_ok=True)

        error_file = error_dir / f"page_{page_num:04d}.json"

        error_data = {
            "page_number": page_num,
            "timestamp": datetime.utcnow().isoformat(),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "error_args": error.args if hasattr(error, "args") else None,
        }

        with open(error_file, "w") as f:
            json.dump(error_data, f, indent=2, default=str)

        logger.error(f"Saved error info: {error_file}")

    def get_errors(self, file_path: str | Path) -> list[dict]:
        """
        Get all errors for a document.

        Args:
            file_path: Source document path

        Returns:
            List of error records
        """
        checkpoint_dir = self._get_checkpoint_dir(file_path)
        error_dir = checkpoint_dir / "errors"

        if not error_dir.exists():
            return []

        errors = []

        for error_file in error_dir.glob("page_*.json"):
            try:
                with open(error_file) as f:
                    errors.append(json.load(f))
            except Exception:
                continue

        return sorted(errors, key=lambda e: e.get("page_number", 0))

    def has_errors(self, file_path: str | Path) -> bool:
        """Check if there are any recorded errors for this document"""
        checkpoint_dir = self._get_checkpoint_dir(file_path)
        error_dir = checkpoint_dir / "errors"
        return error_dir.exists() and any(error_dir.glob("*.json"))
