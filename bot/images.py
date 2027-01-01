"""Prepare Bale images for llama.cpp's multimodal API."""

from __future__ import annotations

import base64
from io import BytesIO


class ImageInputError(RuntimeError):
    pass


def prepare_image(data: bytes, *, max_dimension: int = 1568) -> str:
    """Return a JPEG data URL suitable for an OpenAI-compatible vision request.

    Resizing and re-encoding has two benefits on a CPU runner: it bounds the
    base64 payload and avoids sending very large images through the vision
    encoder.  EXIF orientation is applied before resizing.
    """
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError:
        raise ImageInputError(
            "Pillow is required for image input; install requirements.txt"
        ) from None

    # Refuse decompression bombs instead of allowing an image to exhaust RAM.
    Image.MAX_IMAGE_PIXELS = 40_000_000
    try:
        with Image.open(BytesIO(data)) as source:
            source.load()
            image = ImageOps.exif_transpose(source)
            if image.mode in ("RGBA", "LA") or (
                image.mode == "P" and "transparency" in image.info
            ):
                rgba = image.convert("RGBA")
                flattened = Image.new("RGB", rgba.size, "white")
                flattened.paste(rgba, mask=rgba.getchannel("A"))
                image = flattened
            else:
                image = image.convert("RGB")
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            image.thumbnail((max_dimension, max_dimension), resampling)
            output = BytesIO()
            image.save(output, format="JPEG", quality=85, optimize=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageInputError(f"Unsupported or damaged image: {type(exc).__name__}") from None
    except Image.DecompressionBombError:
        raise ImageInputError("Image dimensions are too large") from None

    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
