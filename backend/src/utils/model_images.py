"""The copy of an image a model reads: each side halved, made from the original.

Every image a turn sends to a model goes through ``build_user_message``, the
one place an image becomes model input: a conversation send (the data URL the
renderer read from the file), a regenerate (the file read again from disk,
``src.utils.image_files``), an Arena panel. Nothing else reduces an image.

The rules, the same for every model (a fixed, known factor; no target size, no
token cap):

* each side is divided by ``DOWNSCALE_FACTOR`` (2), rounded down, never under
  1 px (``downscaled_size``), after the EXIF orientation is applied, so a phone
  photo arrives upright;
* the format is kept: a JPEG stays a JPEG (quality 85), a PNG stays a PNG with
  its alpha, a BMP stays a BMP. A GIF sends its first frame and a WebP is sent
  as a PNG (lossless): a GIF palette cannot hold the resampled colours without
  a second, lossy quantization, and llama-server decodes images with
  stb_image, which reads no WebP. A multi-picture JPEG (MPO, what many phones
  write) sends its first picture as a JPEG;
* the copy carries no metadata (no EXIF, so no orientation a reader could apply
  a second time; no ICC profile, no text chunks).

The copy is made from the original every time an image is sent, and nothing is
ever written back: the screen shows the original file, and a pasted image's
file (written by Electron) or a picked one (the user's) stays as it is. So an
image is never reduced twice, and the same original always gives the same
bytes (a fixed filter, fixed encoder settings, no metadata): llama.cpp keys its
image cache on them, and a regenerate sends what the first send sent.

What Pillow cannot read (a file it refuses, a broken or truncated image, more
pixels than its decompression-bomb limit) is sent as it came, with one WARNING:
the model gets what it got before this module existed.

``from PIL import Image`` loads Pillow's native module (``PIL._imaging``), and
this module is imported at the backend's start (``src.main`` -> the
conversation and Arena services): a build whose Pillow cannot load stops at
its start, which the app-build smoke sees on every OS.

Blocking (decoding and resampling a photo takes a few hundred milliseconds):
call ``build_user_message`` through ``run_in_threadpool`` from async code.
"""

from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass
from typing import Optional, Sequence, Union

from PIL import Image, ImageOps

from src.core.logging import logger

# Each side of the image the model reads is the original's divided by this.
DOWNSCALE_FACTOR = 2

# One filter, one quality: the same original always gives the same bytes.
_RESAMPLE = Image.Resampling.LANCZOS
_JPEG_QUALITY = 85
_PNG_COMPRESS_LEVEL = 6

# The formats the composer accepts (``image_files.IMAGE_EXTENSIONS``); Pillow
# is never asked to try any other reader.
_READ_FORMATS = ("JPEG", "PNG", "GIF", "WEBP", "BMP")

# The format the copy is written in, by the format Pillow read (``MPO`` is how
# it names a multi-picture JPEG).
_WRITE_FORMAT = {
    "JPEG": "JPEG",
    "MPO": "JPEG",
    "PNG": "PNG",
    "BMP": "BMP",
    "GIF": "PNG",
    "WEBP": "PNG",
}
_MIME = {"JPEG": "image/jpeg", "PNG": "image/png", "BMP": "image/bmp"}


@dataclass(frozen=True)
class ModelImage:
    """The copy a model reads: its encoded bytes, their MIME type, and its
    size in pixels (what an image's token cost is computed from)."""

    data: bytes
    mime: str
    width: int
    height: int


def downscaled_size(width: int, height: int) -> tuple[int, int]:
    """The size of the copy a model reads of an upright ``width`` x ``height``
    image: each side divided by ``DOWNSCALE_FACTOR``, rounded down, at least 1."""
    return max(1, width // DOWNSCALE_FACTOR), max(1, height // DOWNSCALE_FACTOR)


def _has_alpha(image: Image.Image) -> bool:
    return image.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in image.info


def _target_mode(image: Image.Image, write_format: str) -> str:
    """The mode the copy is resampled and written in: alpha kept wherever the
    format can hold it, grey kept grey, everything else RGB (a palette is
    resampled in RGB: Pillow resizes a palette image by nearest neighbour)."""
    alpha = _has_alpha(image)
    grey = image.mode in ("1", "L", "LA", "La", "I", "I;16", "F")
    if write_format == "JPEG":
        return "L" if grey else "RGB"
    if alpha:
        return "LA" if grey and write_format == "PNG" else "RGBA"
    return "L" if grey else "RGB"


def _reduce(data: bytes) -> Optional[ModelImage]:
    with Image.open(io.BytesIO(data), formats=_READ_FORMATS) as source:
        write_format = _WRITE_FORMAT.get(source.format or "")
        if write_format is None:
            return None
        # The first frame of an animated GIF or WebP, the first picture of an MPO.
        source.seek(0)
        upright = ImageOps.exif_transpose(source)
    mode = _target_mode(upright, write_format)
    if upright.mode != mode:
        upright = upright.convert(mode)
    size = downscaled_size(*upright.size)
    copy = upright.resize(size, _RESAMPLE)
    # Nothing of the original's metadata reaches the encoder.
    copy.info = {}
    buffer = io.BytesIO()
    if write_format == "JPEG":
        copy.save(buffer, "JPEG", quality=_JPEG_QUALITY, optimize=False, progressive=False)
    elif write_format == "PNG":
        copy.save(buffer, "PNG", compress_level=_PNG_COMPRESS_LEVEL, optimize=False)
    else:
        copy.save(buffer, "BMP")
    return ModelImage(
        data=buffer.getvalue(), mime=_MIME[write_format], width=size[0], height=size[1]
    )


def downscale_image(data: bytes) -> Optional[ModelImage]:
    """The copy a model reads of the image ``data``, or None (one WARNING)
    when Pillow cannot read it. Deterministic: the same ``data`` always gives
    the same bytes."""
    try:
        reduced = _reduce(data)
    except Exception as exc:
        # Whatever a decoder raises on a file it cannot read (OSError for an
        # unidentified or truncated image or a missing codec, Pillow's own
        # error past its decompression-bomb limit, ValueError, EOFError, ...)
        # must not fail the turn: the caller sends the image as it came, and
        # this line names what happened.
        logger.warning(f"Image sent as it came: it could not be reduced ({type(exc).__name__})")
        return None
    if reduced is None:
        logger.warning("Image sent as it came: Pillow read it as another format")
    return reduced


def model_image_url(data_url: str) -> str:
    """The data URL of the copy a model reads of the image in ``data_url``.
    What cannot be reduced (not a base64 data URL, or nothing Pillow reads)
    is returned as it came, with one WARNING."""
    header, sep, payload = data_url.partition(",")
    if not sep or not header.startswith("data:") or not header.endswith(";base64"):
        logger.warning("Image sent as it came: not a base64 data URL")
        return data_url
    try:
        data = base64.b64decode(payload, validate=True)
    except binascii.Error:
        logger.warning("Image sent as it came: its data URL is not valid base64")
        return data_url
    reduced = downscale_image(data)
    if reduced is None:
        return data_url
    return f"data:{reduced.mime};base64,{base64.b64encode(reduced.data).decode('ascii')}"


def build_user_message(question: str, images: Optional[Sequence[str]]) -> Union[str, list]:
    """A turn's user message: the plain question, or, when images are
    attached, multimodal content (a text part, then one ``image_url`` part per
    image, each the reduced copy of ``model_image_url``). Blocking: threadpool."""
    if not images:
        return question
    return [
        {"type": "text", "text": question},
        *[{"type": "image_url", "image_url": {"url": model_image_url(url)}} for url in images],
    ]
