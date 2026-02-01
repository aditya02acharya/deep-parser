"""
Bounding box conversion utilities.

Handles conversion between PDF points and normalized coordinates,
rotation adjustments, and bounding box operations.
"""

from typing import Literal

from deep_parser.models.schema import BoundingBox


def normalize_bbox(
    x0: float, y0: float, x1: float, y1: float, page_width: float, page_height: float
) -> tuple[float, float, float, float]:
    """
    Convert PDF points to normalized coordinates (0.0-1.0).

    Args:
        x0, y0, x1, y1: Bounding box in PDF points
        page_width: Page width in PDF points
        page_height: Page height in PDF points

    Returns:
        Tuple of (x0_norm, y0_norm, x1_norm, y1_norm)
    """
    if page_width <= 0 or page_height <= 0:
        raise ValueError("Page dimensions must be positive")

    x0_norm = max(0.0, min(1.0, x0 / page_width))
    y0_norm = max(0.0, min(1.0, y0 / page_height))
    x1_norm = max(0.0, min(1.0, x1 / page_width))
    y1_norm = max(0.0, min(1.0, y1 / page_height))

    return (x0_norm, y0_norm, x1_norm, y1_norm)


def denormalize_bbox(
    x0_norm: float,
    y0_norm: float,
    x1_norm: float,
    y1_norm: float,
    page_width: float,
    page_height: float,
) -> tuple[float, float, float, float]:
    """
    Convert normalized coordinates to PDF points.

    Args:
        x0_norm, y0_norm, x1_norm, y1_norm: Normalized coordinates (0.0-1.0)
        page_width: Page width in PDF points
        page_height: Page height in PDF points

    Returns:
        Tuple of (x0, y0, x1, y1) in PDF points
    """
    if not all(0.0 <= v <= 1.0 for v in [x0_norm, y0_norm, x1_norm, y1_norm]):
        raise ValueError("Normalized coordinates must be between 0 and 1")
    if page_width <= 0 or page_height <= 0:
        raise ValueError("Page dimensions must be positive")

    x0 = x0_norm * page_width
    y0 = y0_norm * page_height
    x1 = x1_norm * page_width
    y1 = y1_norm * page_height

    return (x0, y0, x1, y1)


def adjust_for_rotation(
    bbox: BoundingBox, rotation: int, page_width: float, page_height: float
) -> BoundingBox:
    """
    Adjust bounding box for page rotation.

    Handles 90, 180, and 270 degree rotations by recalculating
    coordinates relative to the unrotated page.

    Args:
        bbox: Original bounding box
        rotation: Rotation angle (0, 90, 180, 270)
        page_width: Page width in PDF points
        page_height: Page height in PDF points

    Returns:
        Adjusted BoundingBox with corrected coordinates
    """
    if rotation == 0:
        return bbox

    x0, y0, x1, y1 = bbox.x0_pdf, bbox.y0_pdf, bbox.x1_pdf, bbox.y1_pdf

    if rotation == 90:
        # Rotate 90° clockwise: (x, y) -> (height - y, x)
        new_x0 = page_height - y1
        new_y0 = x0
        new_x1 = page_height - y0
        new_y1 = x1
        new_width, new_height = page_height, page_width

    elif rotation == 180:
        # Rotate 180°: (x, y) -> (width - x, height - y)
        new_x0 = page_width - x1
        new_y0 = page_height - y1
        new_x1 = page_width - x0
        new_y1 = page_height - y0
        new_width, new_height = page_width, page_height

    elif rotation == 270:
        # Rotate 270° clockwise (90° counter-clockwise): (x, y) -> (y, width - x)
        new_x0 = y0
        new_y0 = page_width - x1
        new_x1 = y1
        new_y1 = page_width - x0
        new_width, new_height = page_height, page_width

    else:
        raise ValueError(f"Unsupported rotation angle: {rotation}. Must be 0, 90, 180, or 270")

    # Recalculate normalized coordinates
    x0_norm, y0_norm, x1_norm, y1_norm = normalize_bbox(
        new_x0, new_y0, new_x1, new_y1, new_width, new_height
    )

    return BoundingBox(
        x0_pdf=new_x0,
        y0_pdf=new_y0,
        x1_pdf=new_x1,
        y1_pdf=new_y1,
        x0_norm=x0_norm,
        y0_norm=y0_norm,
        x1_norm=x1_norm,
        y1_norm=y1_norm,
        page_width=new_width,
        page_height=new_height,
        page_rotation=rotation,
    )


def merge_overlapping_bboxes(bboxes: list[BoundingBox], iou_threshold: float = 0.5) -> list[BoundingBox]:
    """
    Merge overlapping or nearby bounding boxes.

    Uses IoU (Intersection over Union) to determine which boxes should be merged.

    Args:
        bboxes: List of bounding boxes to merge
        iou_threshold: IoU threshold above which boxes are merged

    Returns:
        List of merged bounding boxes
    """
    if not bboxes:
        return []

    # Sort by area (smaller first)
    sorted_boxes = sorted(bboxes, key=lambda b: b.area_pdf_points())

    merged: list[BoundingBox] = []
    used: set[int] = set()

    for i, bbox1 in enumerate(sorted_boxes):
        if i in used:
            continue

        # Start a new merge group
        group = [bbox1]
        used.add(i)

        # Find all overlapping boxes
        changed = True
        while changed:
            changed = False
            for j, bbox2 in enumerate(sorted_boxes):
                if j in used:
                    continue

                # Check if bbox2 overlaps with any box in the group
                for group_bbox in group:
                    if calculate_iou(group_bbox, bbox2) >= iou_threshold:
                        group.append(bbox2)
                        used.add(j)
                        changed = True
                        break

        # Merge the group into a single bbox
        if len(group) == 1:
            merged.append(group[0])
        else:
            merged.append(merge_bbox_group(group))

    return merged


def merge_bbox_group(bboxes: list[BoundingBox]) -> BoundingBox:
    """
    Merge a group of bounding boxes into one encompassing box.

    Takes the union of all boxes in the group.
    """
    if not bboxes:
        raise ValueError("Cannot merge empty bbox list")

    if len(bboxes) == 1:
        return bboxes[0]

    # Use the page dimensions from the first box
    ref_bbox = bboxes[0]

    # Find min/max coordinates
    x0_pdf = min(b.x0_pdf for b in bboxes)
    y0_pdf = min(b.y0_pdf for b in bboxes)
    x1_pdf = max(b.x1_pdf for b in bboxes)
    y1_pdf = max(b.y1_pdf for b in bboxes)

    # Calculate normalized coords
    x0_norm, y0_norm, x1_norm, y1_norm = normalize_bbox(
        x0_pdf, y0_pdf, x1_pdf, y1_pdf, ref_bbox.page_width, ref_bbox.page_height
    )

    return BoundingBox(
        x0_pdf=x0_pdf,
        y0_pdf=y0_pdf,
        x1_pdf=x1_pdf,
        y1_pdf=y1_pdf,
        x0_norm=x0_norm,
        y0_norm=y0_norm,
        x1_norm=x1_norm,
        y1_norm=y1_norm,
        page_width=ref_bbox.page_width,
        page_height=ref_bbox.page_height,
        page_rotation=ref_bbox.page_rotation,
    )


def calculate_iou(bbox1: BoundingBox, bbox2: BoundingBox, coordinate_system: Literal["pdf", "normalized"] = "pdf") -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.

    Args:
        bbox1, bbox2: Bounding boxes to compare
        coordinate_system: Which coordinate system to use for calculation

    Returns:
        IoU value between 0.0 and 1.0
    """
    if coordinate_system == "pdf":
        x0_1, y0_1, x1_1, y1_1 = bbox1.x0_pdf, bbox1.y0_pdf, bbox1.x1_pdf, bbox1.y1_pdf
        x0_2, y0_2, x1_2, y1_2 = bbox2.x0_pdf, bbox2.y0_pdf, bbox2.x1_pdf, bbox2.y1_pdf
    else:
        x0_1, y0_1, x1_1, y1_1 = bbox1.x0_norm, bbox1.y0_norm, bbox1.x1_norm, bbox1.y1_norm
        x0_2, y0_2, x1_2, y1_2 = bbox2.x0_norm, bbox2.y0_norm, bbox2.x1_norm, bbox2.y1_norm

    # Calculate intersection
    inter_x0 = max(x0_1, x0_2)
    inter_y0 = max(y0_1, y0_2)
    inter_x1 = min(x1_1, x1_2)
    inter_y1 = min(y1_1, y1_2)

    # Check if there's an intersection
    if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
        return 0.0

    inter_area = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)

    # Calculate union
    area1 = (x1_1 - x0_1) * (y1_1 - y0_1)
    area2 = (x1_2 - x0_2) * (y1_2 - y0_2)
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def bbox_area(bbox: BoundingBox, coordinate_system: Literal["pdf", "normalized"] = "pdf") -> float:
    """
    Get the area of a bounding box in the specified coordinate system.

    Args:
        bbox: Bounding box
        coordinate_system: Which coordinate system to use

    Returns:
        Area in the specified coordinate system
    """
    if coordinate_system == "pdf":
        return bbox.area_pdf_points()
    return bbox.area_normalized()


def create_bbox_from_normalized(
    x0_norm: float,
    y0_norm: float,
    x1_norm: float,
    y1_norm: float,
    page_width: float,
    page_height: float,
    rotation: int = 0,
) -> BoundingBox:
    """
    Create a BoundingBox from normalized coordinates.

    Automatically calculates PDF point coordinates.

    Args:
        x0_norm, y0_norm, x1_norm, y1_norm: Normalized coordinates (0.0-1.0)
        page_width: Page width in PDF points
        page_height: Page height in PDF points
        rotation: Page rotation in degrees

    Returns:
        Complete BoundingBox with both coordinate systems
    """
    x0_pdf, y0_pdf, x1_pdf, y1_pdf = denormalize_bbox(
        x0_norm, y0_norm, x1_norm, y1_norm, page_width, page_height
    )

    return BoundingBox(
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
        page_rotation=rotation,
    )


def create_bbox_from_pdf_points(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    page_width: float,
    page_height: float,
    rotation: int = 0,
) -> BoundingBox:
    """
    Create a BoundingBox from PDF point coordinates.

    Automatically calculates normalized coordinates.

    Args:
        x0, y0, x1, y1: Coordinates in PDF points
        page_width: Page width in PDF points
        page_height: Page height in PDF points
        rotation: Page rotation in degrees

    Returns:
        Complete BoundingBox with both coordinate systems
    """
    x0_norm, y0_norm, x1_norm, y1_norm = normalize_bbox(
        x0, y0, x1, y1, page_width, page_height
    )

    return BoundingBox(
        x0_pdf=x0,
        y0_pdf=y0,
        x1_pdf=x1,
        y1_pdf=y1,
        x0_norm=x0_norm,
        y0_norm=y0_norm,
        x1_norm=x1_norm,
        y1_norm=y1_norm,
        page_width=page_width,
        page_height=page_height,
        page_rotation=rotation,
    )


def expand_bbox(
    bbox: BoundingBox,
    expand_percent: float = 0.05,
    expand_pixels: float = 0.0,
) -> BoundingBox:
    """
    Expand a bounding box by a percentage or fixed pixels.

    Useful for adding padding around detected elements.

    Args:
        bbox: Original bounding box
        expand_percent: Percentage to expand (e.g., 0.05 = 5%)
        expand_pixels: Fixed pixels to expand in PDF points

    Returns:
        Expanded bounding box (clipped to page bounds)
    """
    width = bbox.x1_pdf - bbox.x0_pdf
    height = bbox.y1_pdf - bbox.y0_pdf

    expand_x = width * expand_percent + expand_pixels
    expand_y = height * expand_percent + expand_pixels

    new_x0 = max(0, bbox.x0_pdf - expand_x)
    new_y0 = max(0, bbox.y0_pdf - expand_y)
    new_x1 = min(bbox.page_width, bbox.x1_pdf + expand_x)
    new_y1 = min(bbox.page_height, bbox.y1_pdf + expand_y)

    return create_bbox_from_pdf_points(
        new_x0, new_y0, new_x1, new_y1,
        bbox.page_width, bbox.page_height, bbox.page_rotation
    )
