"""The copy of an image a model reads: each side halved, made from the original.

Every image a turn sends to a model goes through ``build_user_message``, the
one place an image becomes model input: a conversation send (the data URL the
renderer read from the file), a regenerate (the file read again from disk,
``src.utils.image_files``). Nothing else reduces an image.

The rules, the same for every model (a fixed, known factor; no target size, no
token cap):

* each side is divided by ``DOWNSCALE_FACTOR`` (2), rounded down, never under
  1 px (``downscaled_size``), after the EXIF orientation is applied, so a phone
  photo arrives upright;
* the format is kept: a JPEG stays a JPEG (quality 85), a PNG stays a PNG with
  its alpha (colour and alpha resampled apart, so a transparent pixel keeps its
  colour for an engine that drops the alpha) and a 16-bit grey PNG stays
  16-bit, a BMP stays a BMP. A GIF sends its first frame and a WebP is sent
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

The image is decoded in memory to make the copy: a JPEG straight at half its
size (libjpeg's DCT scaling), any other format at full size. What Pillow cannot
read (a file it refuses, a broken or truncated image, more pixels than its
decompression-bomb limit) is sent as it came, with one WARNING naming Pillow's
reason: the model gets what it got before this module existed.

``from PIL import Image`` loads Pillow's native module (``PIL._imaging``), the
WebP check below loads ``PIL._webp``, and this module is imported at the
backend's start (``src.main`` -> the conversation service): a build
whose Pillow cannot load, or that lacks WebP, stops at its start, which the
app-build smoke sees on every OS.

Blocking (decoding and resampling a 12-megapixel photo takes about 100 ms):
call ``build_user_message`` through ``run_in_threadpool`` from async code.

``image_facts`` reads back what an image's token cost is computed from (the
sha256 of the copy and its size, from its header only):
``src.agents.image_costs``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Sequence, Union

from PIL import Image, ImageOps, features

from src.core.logging import logger

# WebP is decoded by a native module of its own (``PIL._webp``), which Pillow
# loads only for a WebP and does without when it is missing: loaded here, so a
# build that lacks it stops at its start like one that lacks ``PIL._imaging``.
if not features.check_module("webp"):
    raise ImportError("Pillow cannot read WebP: PIL._webp did not load")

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

# The EXIF orientation tag, and its values that turn the stored picture a
# quarter (its width and height swap).
_ORIENTATION = 0x0112
_QUARTER_TURNS = {5, 6, 7, 8}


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
    format can hold it, grey kept grey, 16-bit grey kept 16-bit in a PNG,
    everything else RGB (a palette is resampled in RGB: Pillow resizes a
    palette image by nearest neighbour)."""
    alpha = _has_alpha(image)
    deep = image.mode in ("I", "I;16", "I;16B", "I;16L")
    grey = deep or image.mode in ("1", "L", "LA", "La", "F")
    if write_format == "JPEG":
        return "L" if grey else "RGB"
    if alpha:
        return "LA" if grey and write_format == "PNG" else "RGBA"
    if deep and write_format == "PNG":
        return "I;16"
    return "L" if grey else "RGB"


def _resample(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """``image`` resized to ``size``. The colour and the alpha are resampled
    apart: Pillow resamples an RGBA or LA image premultiplied, which turns a
    fully transparent pixel black, and the engines drop the alpha without
    compositing it (a white logo on a transparent background would arrive
    black on black)."""
    if image.mode not in ("RGBA", "LA"):
        return image.resize(size, _RESAMPLE)
    colour = image.convert("RGB" if image.mode == "RGBA" else "L").resize(size, _RESAMPLE)
    colour.putalpha(image.getchannel("A").resize(size, _RESAMPLE))
    return colour


def _reduce(data: bytes, max_pixels: Optional[int]) -> Optional[ModelImage]:
    with Image.open(io.BytesIO(data), formats=_READ_FORMATS) as source:
        # The header says it: nothing is decoded yet.
        if max_pixels is not None and source.width * source.height > max_pixels:
            raise ValueError(f"{source.width}x{source.height}, over {max_pixels} pixels")
        write_format = _WRITE_FORMAT.get(source.format or "")
        if write_format is None:
            return None
        # The first frame of an animated GIF or WebP, the first picture of an MPO.
        source.seek(0)
        size = downscaled_size(*source.size)
        if write_format == "JPEG":
            # A JPEG is decoded straight at half its size (libjpeg's DCT
            # scaling): a quarter of the memory, and exact for a factor of 2.
            source.draft(None, size)
        if source.getexif().get(_ORIENTATION) in _QUARTER_TURNS:
            size = (size[1], size[0])
        upright = ImageOps.exif_transpose(source)
    mode = _target_mode(upright, write_format)
    if upright.mode != mode:
        upright = upright.convert(mode)
    copy = _resample(upright, size)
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


def downscale_image(data: bytes, max_pixels: Optional[int] = None) -> Optional[ModelImage]:
    """The copy a model reads of the image ``data``, or None (one WARNING)
    when Pillow cannot read it or when it has more than ``max_pixels``.
    Deterministic: the same ``data`` always gives the same bytes."""
    try:
        reduced = _reduce(data, max_pixels)
    except Exception as exc:
        # Whatever a decoder raises on a file it cannot read (OSError for an
        # unidentified or truncated image or a missing codec, Pillow's own
        # error past its decompression-bomb limit, ValueError, EOFError, ...)
        # must not fail the turn: the caller goes on, and this line names what
        # happened.
        # Pillow's messages are ASCII and carry no user data.
        logger.warning(f"Image not reduced ({type(exc).__name__}: {exc})")
        return None
    if reduced is None:
        logger.warning("Image not reduced: Pillow read it as another format")
    return reduced


def model_image_url(data_url: str) -> str:
    """The data URL of the copy a model reads of the image in ``data_url``.
    What cannot be reduced is returned as it came: the user chose it."""
    return reduced_image_url(data_url) or data_url


def reduced_image_url(data_url: str, max_pixels: Optional[int] = None) -> Optional[str]:
    """The same, or None, with one WARNING, for what cannot be reduced (not a
    base64 data URL, nothing Pillow reads, or more than ``max_pixels``)."""
    header, sep, payload = data_url.partition(",")
    if not sep or not header.startswith("data:") or not header.endswith(";base64"):
        logger.warning("Image not reduced: not a base64 data URL")
        return None
    try:
        data = base64.b64decode(payload, validate=True)
    except binascii.Error:
        logger.warning("Image not reduced: its data URL is not valid base64")
        return None
    reduced = downscale_image(data, max_pixels)
    if reduced is None:
        return None
    return f"data:{reduced.mime};base64,{base64.b64encode(reduced.data).decode('ascii')}"


@dataclass(frozen=True)
class ImageFacts:
    """What an image's token cost is computed from: the sha256 of the bytes
    the model reads (llama.cpp keys its image cache on them) and their upright
    size in pixels (``None`` when Pillow cannot read the image)."""

    sha256: str
    width: Optional[int]
    height: Optional[int]


# ``image_facts`` results by data URL, keyed on the URL's length and hash (not
# the URL itself, so the cache holds no image): a request reads the same
# images on every model call of a turn.
_FACTS_CACHE: "OrderedDict[tuple[int, int], ImageFacts]" = OrderedDict()
_FACTS_CACHE_SIZE = 256
_facts_lock = threading.Lock()


def image_facts(data_url: str) -> ImageFacts:
    """The facts of the image a model reads from ``data_url`` (the reduced
    copy ``build_user_message`` made). Reads the image's header only, never
    its pixels. A URL that is not a base64 data URL, or bytes Pillow cannot
    read, give the sha256 of what there is and no size. Blocking (decoding
    the base64 of a large image takes a few milliseconds): threadpool."""
    key = (len(data_url), hash(data_url))
    with _facts_lock:
        cached = _FACTS_CACHE.get(key)
        if cached is not None:
            _FACTS_CACHE.move_to_end(key)
            return cached
    facts = _read_facts(data_url)
    with _facts_lock:
        _FACTS_CACHE[key] = facts
        while len(_FACTS_CACHE) > _FACTS_CACHE_SIZE:
            _FACTS_CACHE.popitem(last=False)
    return facts


def _read_facts(data_url: str) -> ImageFacts:
    header, sep, payload = data_url.partition(",")
    try:
        if not sep or not header.startswith("data:") or not header.endswith(";base64"):
            raise ValueError("not a base64 data URL")
        data = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error):
        return ImageFacts(hashlib.sha256(data_url.encode("utf-8")).hexdigest(), None, None)
    digest = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data), formats=_READ_FORMATS) as image:
            width, height = image.size
            if image.getexif().get(_ORIENTATION) in _QUARTER_TURNS:
                width, height = height, width
    except Exception:
        # Whatever a decoder raises on a header it cannot read: the image
        # costs its model's fallback (``src.engines.image_tokens``), and the
        # copy that reached the model already said so once (``downscale_image``).
        return ImageFacts(digest, None, None)
    return ImageFacts(digest, width, height)


def build_user_message(question: str, images: Optional[Sequence[str]]) -> Union[str, list]:
    """A turn's user message: the plain question, or, when images are
    attached, multimodal content (a text part, then one ``image_url`` part per
    image, each the reduced copy of ``model_image_url``). Blocking: threadpool.

    Reduced whatever the model: the thread keeps the message, and a later turn
    may run on a vision model."""
    if not images:
        return question
    return [
        {"type": "text", "text": question},
        *[{"type": "image_url", "image_url": {"url": model_image_url(url)}} for url in images],
    ]
