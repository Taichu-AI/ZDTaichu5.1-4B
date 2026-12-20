"""Every trajectory boundary is presented up front, within the image-count limit."""

import copy
import math
from pathlib import Path
from PIL import Image, ImageDraw


def overview(checkpoints, directory, limit=40):
    """Preserve all cameras and time points, packing long traces into labelled sheets.

    Contact-sheet compression affects visual resolution, never temporal coverage;
    inspect_steps can retrieve the original frames when detail is ambiguous.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    images = [
        (i, camera, path)
        for i, cp in enumerate(checkpoints)
        for camera, path in cp["images"].items()
    ]
    if len(images) <= limit:
        return [
            (
                f"Boundary {i}, camera {camera}; AFTER cell {i}, BEFORE cell {i + 1}",
                [path],
            )
            for i, camera, path in images
        ]
    rows = math.ceil(len(checkpoints) / limit)
    pages = []
    for begin in range(0, len(checkpoints), rows):
        selected = checkpoints[begin : begin + rows]
        columns = max(len(cp["images"]) for cp in selected)
        if not columns:
            continue
        canvas = Image.new("RGB", (640 * columns, 510 * len(selected)), "white")
        draw = ImageDraw.Draw(canvas)
        for row, cp in enumerate(selected):
            for col, (camera, path) in enumerate(cp["images"].items()):
                with Image.open(path) as source:
                    frame = source.convert("RGB")
                    frame.thumbnail((640, 480))
                    canvas.paste(frame, (col * 640, row * 510 + 30))
                draw.text(
                    (col * 640 + 4, row * 510 + 7),
                    f"Boundary {begin + row} | {camera} | native step {cp['native_step']}",
                    fill="black",
                )
        path = directory / f"boundaries-{begin:04d}-{begin + len(selected) - 1:04d}.png"
        canvas.save(path)
        pages.append(
            (
                f"All cameras, boundaries {begin} through {begin + len(selected) - 1}, chronological rows. Boundary n = after cell n / before cell n+1. Request original frames if small details are unclear.",
                [str(path.resolve())],
            )
        )
    return pages


def preserve_overview(messages, base_end, limit=50):
    """Keep all up-front overview images; omit only older optional follow-up images."""
    result = copy.deepcopy(messages)
    initial = sum(
        p.get("type") == "image_url"
        for m in result[:base_end]
        if isinstance(m.get("content"), list)
        for p in m["content"]
    )
    if initial > limit:
        raise ValueError("Judge overview exceeds provider image limit")
    extra = [
        p
        for m in result[base_end:]
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p.get("type") == "image_url"
    ]
    for part in extra[: max(0, len(extra) - (limit - initial))]:
        part.clear()
        part.update(
            type="text",
            text="[Older optional inspection image omitted; complete trajectory overview remains available.]",
        )
    return result
