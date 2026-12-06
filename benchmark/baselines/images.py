"""Strict, shared image normalization for all backends."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from .backend import MissingDependencyError


# Matches the existing benchmark inference recipe.  Every provider receives an
# image with the same visual pixel budget.
DEFAULT_MAX_IMAGE_PIXELS = 1_003_520


@dataclass(frozen=True, slots=True)
class PreparedImage:
    jpeg_bytes: bytes
    width: int
    height: int

    def to_pil(self) -> Any:
        """Return a detached RGB Pillow image without exposing source paths."""

        Image, _ = _import_pillow()
        with Image.open(BytesIO(self.jpeg_bytes)) as encoded:
            return encoded.convert("RGB").copy()


def _import_pillow() -> tuple[Any, Any]:
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover - environment-specific branch
        raise MissingDependencyError(
            "Pillow is required for image inputs; install the 'Pillow' package"
        ) from exc
    return Image, ImageOps


def prepare_local_image(
    path: str | Path,
    *,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    strict_missing: bool = True,
    jpeg_quality: int = 90,
) -> PreparedImage | None:
    """Load a local image and normalize it to RGB JPEG bytes.

    Missing images raise ``FileNotFoundError`` by default.  Images above
    ``max_pixels`` are downsampled proportionally with Lanczos before JPEG
    encoding; they are not rejected.  The only non-strict missing-file behavior
    is to return ``None`` so callers can insert an explicit textual marker.
    """

    source_path = Path(path).expanduser()
    if not source_path.is_file():
        if strict_missing:
            raise FileNotFoundError(f"local image does not exist: {source_path}")
        return None
    if max_pixels <= 0:
        raise ValueError("max_pixels must be positive")
    if not 1 <= jpeg_quality <= 95:
        raise ValueError("jpeg_quality must be between 1 and 95")

    Image, ImageOps = _import_pillow()
    with Image.open(source_path) as opened:
        transposed = ImageOps.exif_transpose(opened)
        rgb = transposed.convert("RGB")
        width, height = rgb.size
        if width <= 0 or height <= 0:
            raise ValueError(f"image has invalid dimensions: {source_path}")
        if width * height > max_pixels:
            scale = (max_pixels / (width * height)) ** 0.5
            target_width = max(1, int(width * scale))
            target_height = max(1, int(height * scale))
            # Extremely elongated images can hit the one-pixel clamp on one
            # axis; cap the other axis explicitly in that case.
            if target_width * target_height > max_pixels:
                if target_width >= target_height:
                    target_width = max(1, max_pixels // target_height)
                else:
                    target_height = max(1, max_pixels // target_width)
            resampling = getattr(Image, "Resampling", Image)
            rgb = rgb.resize((target_width, target_height), resampling.LANCZOS)
        output = BytesIO()
        rgb.save(output, format="JPEG", quality=jpeg_quality)
        return PreparedImage(output.getvalue(), rgb.width, rgb.height)
