from __future__ import annotations

import base64
import binascii
import io

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 40_000_000  # decompression-bomb guard


def decode_image(data: str | None, max_mb: float) -> Image.Image | None:
    """The uploaded photo (raw base64 or a data: URL) as an RGB image; None when nothing was sent."""
    if not data:
        return None
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        raw = base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(422, "image_base64 is not valid base64") from exc
    if len(raw) > max_mb * 1024 * 1024:
        raise HTTPException(413, f"image larger than {max_mb:g} MB")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "image_base64 is not a readable image") from exc
    return img.convert("RGB")
