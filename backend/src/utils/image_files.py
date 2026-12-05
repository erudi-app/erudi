"""Read a question's stored image back from disk, as the data URL a turn sends.

A turn's images reach the backend as data URLs the renderer read itself
(``fs:readImageAsDataURL``, ``frontend/src/utils/imageReader.js``). A
regenerated question is rebuilt by the backend from its stored row, whose
``[image_path:...]`` markers name the files: this module reads them with the
same checks as the renderer's reader, so a file the thread would not show is
never sent to a model either.

* the real path (symlinks resolved) must carry an image extension;
* the file is opened once, without following a symlink where the system can
  refuse one and without blocking (a FIFO named ``*.png`` never holds the
  turn), and that handle must be a regular file within ``MAX_IMAGE_BYTES``
  before a byte is read;
* its first bytes must be a JPEG, PNG, GIF, WebP or BMP signature, which
  gives the MIME type.

No list of allowed folders: an image attached from anywhere on the disk is
read again. Blocking: call it through ``run_in_threadpool`` from async code.
"""

from __future__ import annotations

import base64
import os
import stat
from pathlib import Path
from typing import Optional

# What the composer accepts (``frontend/src/utils/imageLimits.js``).
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024


def sniff_image_type(head: bytes) -> Optional[str]:
    """The MIME type the first bytes announce, or None
    (``frontend/src/utils/imageSignature.js``)."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"BM"):
        return "image/bmp"
    return None


def read_image_data_url(path: str) -> tuple[Optional[str], Optional[str]]:
    """``(data_url, None)`` for a readable image, else ``(None, reason)``:
    ``missing`` (no file there any more) or ``unreadable`` (not an image,
    too large, or not readable) -- the reason keys of an attachment notice
    (``src.utils.attachment_utils.REASON_TEXT``)."""
    try:
        real = Path(path).resolve(strict=True)
    except FileNotFoundError:
        return None, "missing"
    except (OSError, RuntimeError):
        # A symlink loop (ELOOP), a path the user may not read.
        return None, "unreadable"
    if real.suffix.lower() not in IMAGE_EXTENSIONS:
        return None, "unreadable"
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(real, flags)
    except FileNotFoundError:
        return None, "missing"
    except OSError:
        # ELOOP: the path became a symlink after it was resolved.
        return None, "unreadable"
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_IMAGE_BYTES:
            return None, "unreadable"
        with os.fdopen(fd, "rb") as handle:
            fd = None
            # One byte past the cap tells a file that grew since it was measured.
            data = handle.read(MAX_IMAGE_BYTES + 1)
    except OSError:
        return None, "unreadable"
    finally:
        if fd is not None:
            os.close(fd)
    if len(data) > MAX_IMAGE_BYTES:
        return None, "unreadable"
    mime = sniff_image_type(data[:16])
    if mime is None:
        return None, "unreadable"
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}", None
