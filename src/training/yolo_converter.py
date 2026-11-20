
"""Strict conversion of reviewed XYXY annotations to YOLO format."""
import math


class YOLOConversionError(ValueError):
    pass


def xyxy_to_yolo(
    class_id,
    bbox,
    width,
    height,
    *,
    decimals=6
):
    if (
        isinstance(class_id, bool)
        or not isinstance(class_id, int)
        or class_id < 0
    ):
        raise YOLOConversionError(
            "class_id must be a non-negative integer"
        )

    if width <= 0 or height <= 0:
        raise YOLOConversionError(
            "Image dimensions must be positive"
        )

    values = list(bbox)

    if len(values) != 4:
        raise YOLOConversionError(
            "bbox must contain x1,y1,x2,y2"
        )

    try:
        x1, y1, x2, y2 = map(float, values)
    except (TypeError, ValueError) as exc:
        raise YOLOConversionError(
            "Coordinates must be numeric"
        ) from exc

    if not all(
        math.isfinite(v)
        for v in (x1, y1, x2, y2)
    ):
        raise YOLOConversionError(
            "Coordinates must be finite"
        )

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        raise YOLOConversionError(
            "Bounding box is outside image bounds"
        )

    cx = (x1+x2)/(2*width)
    cy = (y1+y2)/(2*height)
    bw = (x2-x1)/width
    bh = (y2-y1)/height

    return (
        f"{class_id} {cx:.{decimals}f} "
        f"{cy:.{decimals}f} {bw:.{decimals}f} "
        f"{bh:.{decimals}f}"
    )


def annotations_to_yolo(annotations, width, height):
    rows = []

    for item in annotations:
        class_id = item.get(
            "class_id",
            item.get("class")
        )

        if isinstance(class_id, str):
            try:
                class_id = int(class_id)
            except ValueError as exc:
                raise YOLOConversionError(
                    f"Invalid class ID: {class_id}"
                ) from exc

        rows.append(
            xyxy_to_yolo(
                class_id,
                item.get("bbox_xyxy", []),
                width,
                height
            )
        )

    return "\n".join(rows) + ("\n" if rows else "")
