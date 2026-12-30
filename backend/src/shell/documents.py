"""``doc`` and ``look``: what the shell reads that is no plain text (#890).

``doc <file> [range]`` prints the text of a PDF, Word, Excel, CSV or text file,
through the extractors of the knowledge base: the pages of a PDF, the lines of
anything else. Alone in its command it prints one part that fits what the
model reads of an output, then the command that reads the next one; in a pipe
or a redirection, the whole range.

``look <image>`` shows an image to a model that sees them. An image cannot go
through an output: its copy (``src.utils.model_images``) is handed to the tool,
which puts it in its result (``src.shell.tool``).

Both are reads. They find a file through the folders mounted in the instance
that runs them, and its real path must stay inside its mount: they reach
nothing ``cat`` does not. (bashkit's own file handle stops at 10 MB.)

**Bounds.** A parser may be slow or stuck on a hostile file, and no thread can
be killed. Each command works in a thread of its own, ``READERS`` at most in
the process: past its time, or on a Stop, an exception is raised in the thread
and ends it at its next Python instruction (a call into C, lxml's or zlib's on
an input the bounds below and ``src.ingestion.bounds`` keep small, returns
first); its place is free again once it has ended.
"""

from __future__ import annotations

import asyncio
import ctypes
import os
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

from src.core.exceptions import (
    DocumentTooLargeException,
    InvalidInputException,
    UnreadableDocumentException,
)
from src.core.logging import logger
from src.ingestion.extractors import pdf
from src.ingestion.reader import IMAGE_EXTENSIONS, DocumentReader
from src.shell.fallback import _absolute
from src.shell.reads import DOC, LOOK, _unquoted
from src.shell.readonly import Shown
from src.utils.attachment_utils import counted, document_parts
from src.utils.image_files import read_image_data_url
from src.utils.model_images import model_image_url

ATTACHMENTS = "attachments"  # under ``readonly.MOUNT``
MAX_DOC_BYTES = 100 * 1024 * 1024
# A PDF stops between two pages at this time; past the grace, whatever is read
# is interrupted. Under the shell's own limit, so the command can say so.
DOC_SECONDS = 20.0
GRACE_SECONDS = 4.0
READERS = 2
# One part, under what the model reads of an output, with room for its note.
PART_CHARS = 7400
LAST_PART_CHARS = 1000
MAX_PIPED_CHARS = 8_000_000
MAX_IMAGES = 4

_RANGE = re.compile(r"(\d{1,9})(-?)(\d{0,9})")
_RANGE_OPTIONS = frozenset({"--pages", "--page", "--lines", "--line", "-p", "-l"})
_ELSEWHERE = set("|<>`&(")

DOC_USAGE = (
    "usage: doc <file> [range]: pages of a PDF, lines of a Word, Excel, CSV or text file, "
    "as 5, 5-9 or 5-\n"
)
LOOK_USAGE = "usage: look <image>\n"
ONE_IMAGE = "this model reads one image at a time"
NO_VISION = "look: this model cannot see images\n"
BUSY = "{name}: other documents are still being read; run it again in a moment\n"
TOO_LONG = "{name}: it took too long to read and was stopped\n"

_slots = threading.BoundedSemaphore(READERS)


class _Failed(Exception):
    """What a command says instead of its output."""


class _Interrupted(BaseException):
    """Raised in a reading thread past its time: no extractor catches it."""


class _Busy(Exception):
    pass


async def _bounded(work: Callable[[], object], seconds: float):
    """``work()`` in a thread of its own; ``TimeoutError`` past ``seconds``,
    ``_Busy`` when every place is taken."""
    if not _slots.acquire(blocking=False):
        raise _Busy
    loop = asyncio.get_running_loop()
    done = loop.create_future()
    lock = threading.Lock()
    ended = False

    def settle(result, error) -> None:
        if done.done():
            return
        if error is not None:
            done.set_exception(error)
        else:
            done.set_result(result)

    def run() -> None:
        nonlocal ended
        result = error = None
        try:
            try:
                result = work()
            except Exception as exc:  # handed to the caller
                error = exc
            with lock:
                ended = True
        except _Interrupted:  # nobody waits for it any more
            ended = True
        finally:
            _slots.release()
        try:
            loop.call_soon_threadsafe(settle, result, error)
        except RuntimeError:
            pass  # the loop closed meanwhile: nobody waits

    thread = threading.Thread(target=run, name="shell-document", daemon=True)
    thread.start()
    try:
        return await asyncio.wait_for(done, seconds)
    except (asyncio.CancelledError, TimeoutError):
        with lock:
            if not ended:
                ctypes.pythonapi.PyThreadState_SetAsyncExc(
                    ctypes.c_ulong(thread.ident), ctypes.py_object(_Interrupted)
                )
        raise


@dataclass
class _Run:
    """One command of the shell: where its folders are, how much of the output
    the model reads is left, the images it showed."""

    places: list = field(default_factory=list)
    # None: the output goes elsewhere (a pipe, a file).
    room: Optional[int] = None
    images: list = field(default_factory=list)


class Documents:
    """``doc`` and ``look`` in one conversation's shell. ``attachments``: the
    folder of its copies, shown at ``/erudi/attachments``; ``vision``: whether
    the model sees images; ``one_image``: only one per request."""

    def __init__(
        self,
        attachments: Optional[Path] = None,
        *,
        vision: bool = False,
        one_image: bool = False,
    ):
        self.attachments = attachments
        self.vision = vision
        self.one_image = one_image
        self._run = _Run()

    def folders(self) -> tuple:
        return (Shown(ATTACHMENTS, self.attachments),) if self.attachments else ()

    def begin(self, command: str, places: list) -> None:
        """The next command: its text, and ``(path in the shell, folder)`` for
        each folder mounted in its instance."""
        direct = not _ELSEWHERE & set(_unquoted(command).replace("&&", ""))
        self._run = _Run(
            sorted(places, key=lambda place: -len(place[0])), PART_CHARS if direct else None
        )

    def taken(self) -> tuple:
        """The images the command showed."""
        return tuple(self._run.images)

    def builtins(self) -> dict:
        return {DOC: self._doc, LOOK: self._look}

    # ------------------------------------------------------------ the commands

    async def _doc(self, context):
        words = [arg for arg in context.argv if arg not in _RANGE_OPTIONS]
        if len(words) == 2 and _range(words[1]) is None:
            words.reverse()  # ``doc -p 3 report.pdf``
        asked = _range(words[1]) if len(words) == 2 else (1, None)
        if not 1 <= len(words) <= 2 or asked is None:
            return _result(stderr=DOC_USAGE)
        run = self._run

        def work():
            with _found(context, words[0], run.places) as path:
                return _read(path, words[0], asked, run.room, self.vision)

        said = await self._work(DOC, work)
        if isinstance(said, str):
            return _result(stderr=said)
        stdout, stderr = said
        if run.room is not None:
            run.room = max(LAST_PART_CHARS, run.room - len(stdout))
        return _result(stdout, stderr, 0)

    async def _look(self, context):
        if not context.argv:
            return _result(stderr=LOOK_USAGE)
        if not self.vision:
            return _result(stderr=NO_VISION)
        run = self._run
        out, errors = [], []
        for name in context.argv:
            if self.one_image and run.images:
                errors.append(f"look: {ONE_IMAGE}; run look again for the next\n")
                break
            if len(run.images) >= MAX_IMAGES:
                errors.append(f"look: at most {MAX_IMAGES} images in one command\n")
                break

            def work(name=name):
                with _found(context, name, run.places) as path:
                    url, _reason = read_image_data_url(str(path))
                    if url is None:
                        raise _Failed(f"{name}: not an image it reads, or larger than 20 MB")
                    return (model_image_url(url),)

            said = await self._work(LOOK, work)
            if isinstance(said, str):
                errors.append(said)
            else:
                run.images.append(said[0])
                only = f" ({ONE_IMAGE}: the last one shown)" if self.one_image else ""
                out.append(f"{name}: shown to you after this result{only}\n")
        return _result("".join(out), "".join(errors), 1 if errors else 0)

    @staticmethod
    async def _work(name: str, work):
        """What ``work`` returns, or the line that says why not."""
        try:
            return await _bounded(work, DOC_SECONDS + GRACE_SECONDS)
        except _Failed as exc:
            return f"{name}: {exc}\n"
        except _Busy:
            return BUSY.format(name=name)
        except TimeoutError:
            logger.warning(f"Shell {name}: stopped after {DOC_SECONDS + GRACE_SECONDS:.0f} s")
            return TOO_LONG.format(name=name)
        except OSError as exc:
            logger.warning(f"Shell {name}: a file could not be read: {type(exc).__name__}")
            return f"{name}: the file cannot be read ({type(exc).__name__})\n"
        except Exception:
            # The extractor's own failure: a defect, and the command failed.
            logger.exception(f"Shell {name}: extraction failed")
            return f"{name}: the app could not extract its text\n"


def _result(stdout: str = "", stderr: str = "", exit_code: int = 1):
    from bashkit import BuiltinResult

    return BuiltinResult(stdout=stdout, stderr=stderr, exit_code=exit_code)


def _range(word: str) -> Optional[tuple]:
    """``(first, last)``, ``last`` None to the end; None when it is no range."""
    match = _RANGE.fullmatch(word)
    if match is None or (match[3] and not match[2]):
        return None
    first = max(1, int(match[1]))
    if not match[2]:
        return first, first
    return (first, int(match[3])) if match[3] else (first, None)


@contextmanager
def _found(context, name: str, places: list) -> Iterator[Path]:
    """The file ``name`` of the shell, on the disk: itself, or a copy for the
    time of the reading when it is in the shell's scratch space."""
    path = str(_absolute(name, context.cwd))
    for mount, folder in places:
        if path == mount or path.startswith(f"{mount}/"):
            root = os.path.realpath(folder)
            real = os.path.realpath(os.path.join(root, *path[len(mount) :].split("/")))
            if real != root and not real.startswith(root + os.sep):
                raise _Failed(f"{name}: no such file")
            if os.path.isdir(real):
                raise _Failed(f"{name}: a folder; give it a file")
            if not os.path.isfile(real):
                raise _Failed(f"{name}: no such file")
            yield Path(real)
            return
    try:
        data = context.fs.read_file(path)
    except Exception:  # bashkit's own errors: absent, a folder, too large
        raise _Failed(f"{name}: no such file") from None
    with tempfile.TemporaryDirectory(prefix="erudi-doc-") as folder:
        copy = Path(folder, "file" + os.path.splitext(path)[1])
        copy.write_bytes(data)
        yield copy


# ------------------------------------------------------------ the text


def _read(path: Path, name: str, asked: tuple, room: Optional[int], vision: bool) -> tuple:
    """``(stdout, stderr)`` of ``doc`` for the parts ``asked``."""
    _check_size(path, name)
    if path.suffix.lower() == ".pdf":
        try:
            pages = pdf.PdfPages(path)
        except UnreadableDocumentException:
            raise _Failed(_damaged(name)) from None
        unit, count = "page", pages.count

        def part(number: int) -> str:
            return f"[page {number}]\n{pages.text(number)}\n"
    else:
        lines = _lines(path, name, vision)
        unit, count = "line", len(lines)

        def part(number: int) -> str:
            return f"{lines[number - 1]}\n"

    first, last = asked[0], min(asked[1] or count, count)
    if first > last:
        raise _Failed(f"{name}: it has {counted(count, unit + 's')}")
    until = time.monotonic() + DOC_SECONDS
    limit = MAX_PIPED_CHARS if room is None else room
    out, size, number, reason = [], 0, first, "the output is long"
    while number <= last:
        if out and time.monotonic() > until:
            reason = f"{DOC_SECONDS:.0f} seconds"
            break
        try:
            text = part(number)
        except UnreadableDocumentException:
            raise _Failed(_damaged(name)) from None
        if out and size + len(text) > limit:
            break
        out.append(text)
        size += len(text)
        number += 1
    text = "".join(out)
    if unit == "page" and not re.sub(r"\[page \d+\]|\s", "", text):
        text += "[no text on these pages (a scan?)]\n"
    following = f'doc "{name}" {number}-'
    if room is None:
        stopped = number <= last
        return text, (
            f"doc: stopped at {unit} {number - 1} of {count} ({reason}). Go on with: {following}\n"
            if stopped
            else ""
        )
    if len(text) > room and len(out) == 1:
        # One page, or one line, longer than the whole output.
        text = text[:room]
        start = len(text.encode()) + 1
        return (
            f"{text}\n[{unit} {first} of {count}, its beginning. Go on with: "
            f'doc "{name}" {first} | tail -c +{start} | head -c {LAST_PART_CHARS * 6}]\n',
            "",
        )
    end = f" Go on with: {following}]" if number <= count else ": the end]"
    dot = "." if number <= count else ""
    shown = f"{unit} {first}" if number - 1 == first else f"{unit}s {first}-{number - 1}"
    return f"{text}[{shown} of {count}{dot}{end}\n", ""


def _damaged(name: str) -> str:
    return f"{name}: damaged, protected by a password, or not the format its extension says"


def _check_size(path: Path, name: str) -> None:
    if path.stat().st_size > MAX_DOC_BYTES:
        raise _Failed(f"{name}: too large to be read ({MAX_DOC_BYTES // 1024**2} MB at most)")


def _lines(path: Path, name: str, vision: bool) -> list:
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        raise _Failed(
            f"{name}: an image; " + ("use look" if vision else "this model cannot see images")
        )
    try:
        document = DocumentReader().read(path)
    except InvalidInputException:
        raise _Failed(f"{name}: not a type it reads; use cat for a text file") from None
    except DocumentTooLargeException as exc:
        raise _Failed(f"{name}: too large to be read ({exc.reason})") from None
    except UnreadableDocumentException:
        raise _Failed(_damaged(name)) from None
    _unit, lines = document_parts(document)
    return lines
