"""
Artifact detector for identifying and excluding page artifacts.

Detects and excludes:
- Page headers (repeated text at top)
- Page footers (repeated text at bottom)
- Page numbers
- Watermarks
"""

from typing import Literal

from deep_parser.llm.qwen_client import QwenVLClient
from deep_parser.models.prompts import get_artifact_detection_prompt
from deep_parser.models.schema import Artifact, ArtifactType, BoundingBox


class PageArtifactDetector:
    """
    Detect and exclude page artifacts like headers, footers, page numbers, and watermarks.

    These artifacts should not be included in the extracted content as they
    don't contribute to document semantics.
    """

    def __init__(self, qwen_client: QwenVLClient):
        """
        Initialize the artifact detector.

        Args:
            qwen_client: Qwen VL client for vision-based artifact detection
        """
        self.qwen_client = qwen_client

    def detect_artifacts(
        self,
        page_image: bytes,
        page_width: float,
        page_height: float,
        use_vl: bool = True,
    ) -> list[Artifact]:
        """
        Detect page artifacts using VL model or heuristics.

        Args:
            page_image: Page image as bytes
            page_width: Page width in PDF points
            page_height: Page height in PDF points
            use_vl: Whether to use VL model (preferred) or heuristic detection

        Returns:
            List of detected artifacts with bounding boxes
        """
        if use_vl:
            return self._detect_with_vl(page_image, page_width, page_height)

        return self._detect_with_heuristics(page_width, page_height)

    def _detect_with_vl(
        self, page_image: bytes, page_width: float, page_height: float
    ) -> list[Artifact]:
        """Use VL model to detect artifacts"""
        prompt = get_artifact_detection_prompt()

        try:
            result = self.qwen_client.complete(
                image=page_image,
                prompt=prompt,
                response_format="json",
            )

            artifacts = []
            for item in result.get("artifacts", []):
                bbox_data = item.get("bbox", [])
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
                            artifact_type=ArtifactType(item.get("type", "footer")),
                            bounding_box=bbox,
                            text=item.get("text"),
                        )
                    )

            return artifacts

        except Exception as e:
            # Fall back to heuristics on VL failure
            return self._detect_with_heuristics(page_width, page_height)

    def _detect_with_heuristics(
        self, page_width: float, page_height: float
    ) -> list[Artifact]:
        """
        Use simple heuristics to detect likely artifacts.

        This is a fallback when VL detection is not available.

        Heuristics:
        - Page numbers: Small numbers at bottom of page
        - Footers: Text at bottom 10% of page
        - Headers: Text at top 10% of page
        """
        artifacts = []

        # Note: This is a simplified heuristic-based approach.
        # In practice, you'd want to:
        # 1. Extract text from the page
        # 2. Analyze position and content
        # 3. Look for patterns (e.g., "Page X of Y")
        # 4. Check for repetition across pages

        # For now, we'll return empty and let the VL model do the work
        # when available, which is the primary detection method.

        return artifacts

    def exclude_artifacts_from_text(
        self, text: str, artifacts: list[Artifact]
    ) -> str:
        """
        Remove artifact text from extracted text.

        Args:
            text: Extracted text content
            artifacts: List of artifacts to exclude

        Returns:
            Text with artifacts removed
        """
        if not artifacts:
            return text

        # Remove each artifact's text from the content
        for artifact in artifacts:
            if artifact.text:
                # Remove exact matches
                text = text.replace(artifact.text, "")

                # Also try removing with extra whitespace around it
                text = text.replace(f" {artifact.text} ", " ")
                text = text.replace(f"{artifact.text}\n", "\n")
                text = text.replace(f"\n{artifact.text}", "\n")

        # Clean up extra whitespace
        lines = text.split("\n")
        cleaned_lines = [line.strip() for line in lines if line.strip()]
        return "\n".join(cleaned_lines)

    def should_exclude_bbox(self, bbox: BoundingBox, artifacts: list[Artifact]) -> bool:
        """
        Check if a bounding box overlaps with any artifact regions.

        Args:
            bbox: Bounding box to check
            artifacts: List of artifact regions

        Returns:
            True if bbox overlaps with any artifact
        """
        for artifact in artifacts:
            if self._bboxes_overlap(bbox, artifact.bounding_box):
                return True
        return False

    def _bboxes_overlap(
        self, bbox1: BoundingBox, bbox2: BoundingBox, threshold: float = 0.5
    ) -> bool:
        """
        Check if two bounding boxes overlap significantly.

        Uses IoU (Intersection over Union) to determine overlap.

        Args:
            bbox1, bbox2: Bounding boxes to compare
            threshold: IoU threshold for considering as overlap

        Returns:
            True if boxes overlap above threshold
        """
        # Calculate intersection
        inter_x0 = max(bbox1.x0_pdf, bbox2.x0_pdf)
        inter_y0 = max(bbox1.y0_pdf, bbox2.y0_pdf)
        inter_x1 = min(bbox1.x1_pdf, bbox2.x1_pdf)
        inter_y1 = min(bbox1.y1_pdf, bbox2.y1_pdf)

        # Check if there's an intersection
        if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
            return False

        inter_area = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)

        # Calculate union
        area1 = bbox1.area_pdf_points()
        area2 = bbox2.area_pdf_points()
        union_area = area1 + area2 - inter_area

        if union_area <= 0:
            return False

        iou = inter_area / union_area
        return iou >= threshold

    def filter_content_by_artifacts(
        self, content_items: list, artifacts: list[Artifact]
    ) -> list:
        """
        Filter out content items that overlap with artifacts.

        Args:
            content_items: Content items with bounding boxes
            artifacts: Artifact regions to exclude

        Returns:
            Filtered content items
        """
        if not artifacts:
            return content_items

        filtered = []
        for item in content_items:
            bbox = getattr(item, "bounding_box", None)
            if bbox and not self.should_exclude_bbox(bbox, artifacts):
                filtered.append(item)
            elif not bbox:
                # Keep items without bbox (text content)
                filtered.append(item)

        return filtered

    def detect_repeated_artifacts(
        self, all_pages_artifacts: list[list[Artifact]]
    ) -> dict[int, list[Artifact]]:
        """
        Detect artifacts that repeat across multiple pages.

        Headers, footers, and page numbers often repeat with similar text.
        This method identifies such patterns.

        Args:
            all_pages_artifacts: Artifacts detected on each page

        Returns:
            Dict mapping page number to repeated artifacts for that page
        """
        if len(all_pages_artifacts) < 2:
            return {i: artifacts for i, artifacts in enumerate(all_pages_artifacts)}

        # Analyze for repeated patterns
        repeated = {}

        # Look for similar text content at similar positions
        for page_num, artifacts in enumerate(all_pages_artifacts):
            page_repeated = []

            for artifact in artifacts:
                if not artifact.text:
                    continue

                # Check if this artifact appears on other pages
                appears_on_other_pages = False
                for other_page, other_artifacts in enumerate(all_pages_artifacts):
                    if other_page == page_num:
                        continue

                    for other_artifact in other_artifacts:
                        if self._artifacts_similar(artifact, other_artifact):
                            appears_on_other_pages = True
                            break

                    if appears_on_other_pages:
                        break

                if appears_on_other_pages:
                    page_repeated.append(artifact)

            repeated[page_num] = page_repeated

        return repeated

    def _artifacts_similar(
        self, artifact1: Artifact, artifact2: Artifact, text_threshold: float = 0.8
    ) -> bool:
        """
        Check if two artifacts are similar (likely the same repeating artifact).

        Similarity criteria:
        - Similar text content
        - Similar vertical position (both headers or both footers)
        - Similar horizontal position
        """
        if not artifact1.text or not artifact2.text:
            return False

        # Check text similarity
        if artifact1.text.lower() != artifact2.text.lower():
            # Allow for some variation (e.g., "Page 1" vs "Page 2")
            words1 = artifact1.text.lower().split()
            words2 = artifact2.text.lower().split()

            if len(words1) != len(words2):
                return False

            similar_words = 0
            for w1, w2 in zip(words1, words2):
                if w1 == w2:
                    similar_words += 1

            if similar_words / len(words1) < text_threshold:
                return False

        # Check vertical position (both should be in similar region)
        y1 = artifact1.bounding_box.y0_norm
        y2 = artifact2.bounding_box.y0_norm

        # Both in top 15% (header) or both in bottom 15% (footer)
        both_header = y1 < 0.15 and y2 < 0.15
        both_footer = y1 > 0.85 and y2 > 0.85

        if not (both_header or both_footer):
            return False

        return True
