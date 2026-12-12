"""The copy of an image a model reads: each side halved, from the original.

Every image a turn sends goes through ``src.utils.model_images`` once, where
the user message is built (``build_user_message``): a conversation send, a
regenerate (its files read again from disk), an Arena panel. The copy is made
from the original every time and the stored file is never rewritten, so it is
never reduced twice, and the same original always gives the same bytes (the
llama.cpp image cache keys on them).

* each side is divided by 2, rounded down, never under 1 px;
* the EXIF orientation is applied first, and the copy carries no metadata;
* a JPEG stays a JPEG (quality 85), a PNG stays a PNG with its alpha, a BMP
  stays a BMP; a GIF (its first frame) and a WebP become a PNG;
* what Pillow cannot read is sent as it came.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image, features

import src.domains.conversations.services as conversation_services
import src.utils.model_images as model_images
from src.core import config
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.utils.model_images import (
    DOWNSCALE_FACTOR,
    build_user_message,
    downscale_image,
    downscaled_size,
    model_image_url,
)
from tests.test_regenerate_turn import _PrefixEngine, _recording, _regenerate, _spy_user_message
from tests.test_turn_lifecycle import TURN_1, TURN_2, _consume

_ORIENTATION = 0x0112


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _PrefixEngine)
    monkeypatch.setattr(_PrefixEngine, "forgotten", [])


@pytest.fixture
def pasted_dir(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "pasted-images"
    folder.mkdir(parents=True)
    monkeypatch.setattr(conversation_services, "pasted_images_dir", lambda: folder)
    return folder


def _encode(image: Image.Image, fmt: str, **params) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, fmt, **params)
    return buffer.getvalue()


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _decoded(data_url: str) -> tuple[str, bytes]:
    header, payload = data_url.split(",", 1)
    assert header.startswith("data:") and header.endswith(";base64")
    return header[len("data:") : -len(";base64")], base64.b64decode(payload)


def _open(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _photo(width: int, height: int) -> bytes:
    """A JPEG with some structure (a gradient), not a flat colour."""
    image = Image.linear_gradient("L").resize((width, height)).convert("RGB")
    return _encode(image, "JPEG", quality=92)


def _half_transparent_png(size: int = 64) -> bytes:
    """Left half fully transparent, right half opaque red."""
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    image.paste((255, 0, 0, 255), (size // 2, 0, size, size))
    return _encode(image, "PNG")


@pytest.mark.unit
class TestTheFactor:
    def test_each_side_is_halved_rounded_down_never_under_one_pixel(self):
        assert DOWNSCALE_FACTOR == 2
        assert downscaled_size(4000, 3000) == (2000, 1500)
        assert downscaled_size(5, 3) == (2, 1)
        assert downscaled_size(1, 1) == (1, 1)
        assert downscaled_size(1, 7) == (1, 3)

    def test_a_4000x3000_jpeg_becomes_a_2000x1500_jpeg(self):
        reduced = downscale_image(_photo(4000, 3000))

        assert reduced is not None
        assert (reduced.width, reduced.height) == (2000, 1500)
        assert reduced.mime == "image/jpeg"
        image = _open(reduced.data)
        assert image.format == "JPEG"
        assert image.size == (2000, 1500)

    def test_a_jpeg_with_odd_sides_decoded_at_half_size_is_rounded_down(self):
        reduced = downscale_image(_photo(4001, 3001))

        assert (reduced.width, reduced.height) == (2000, 1500)
        assert _open(reduced.data).size == (2000, 1500)

    def test_a_one_pixel_image_stays_one_pixel(self):
        reduced = downscale_image(_encode(Image.new("RGB", (1, 1), (9, 9, 9)), "PNG"))

        assert (reduced.width, reduced.height) == (1, 1)
        assert _open(reduced.data).size == (1, 1)

    def test_odd_sides_are_rounded_down(self):
        reduced = downscale_image(_encode(Image.new("RGB", (5, 3), (9, 9, 9)), "PNG"))

        assert _open(reduced.data).size == (2, 1)


@pytest.mark.unit
class TestTheFormat:
    def test_a_png_with_alpha_stays_a_png_with_alpha(self):
        reduced = downscale_image(_half_transparent_png())

        assert reduced.mime == "image/png"
        image = _open(reduced.data)
        assert image.format == "PNG"
        assert image.mode == "RGBA"
        assert image.size == (32, 32)
        assert image.getpixel((4, 16))[3] == 0
        assert image.getpixel((28, 16)) == (255, 0, 0, 255)

    def test_a_transparent_pixel_keeps_its_colour_once_the_alpha_is_dropped(self):
        # The engines drop the alpha channel without compositing: a white
        # logo on a transparent background must not turn black.
        source = Image.new("RGBA", (64, 64), (255, 255, 255, 0))
        source.paste((255, 0, 0, 255), (32, 0, 64, 64))
        reduced = downscale_image(_encode(source, "PNG"))

        image = _open(reduced.data)
        assert image.getpixel((4, 16)) == (255, 255, 255, 0)
        assert image.convert("RGB").getpixel((4, 16)) == (255, 255, 255)
        assert image.getpixel((28, 16)) == (255, 0, 0, 255)

    def test_a_transparent_grey_pixel_keeps_its_grey_once_the_alpha_is_dropped(self):
        source = Image.new("LA", (64, 64), (200, 0))
        source.paste((40, 255), (32, 0, 64, 64))
        reduced = downscale_image(_encode(source, "PNG"))

        image = _open(reduced.data)
        assert image.mode == "LA"
        assert image.getpixel((4, 16)) == (200, 0)
        assert image.getpixel((28, 16)) == (40, 255)

    def test_a_16_bit_grey_png_keeps_its_levels(self):
        source = Image.new("I;16", (40, 40), 32768)
        source.paste(Image.new("I;16", (20, 40), 1000), (20, 0))
        reduced = downscale_image(_encode(source, "PNG"))

        image = _open(reduced.data)
        assert image.format == "PNG"
        assert image.size == (20, 20)
        assert image.mode.startswith("I")
        # Mid-grey stays mid-grey (clipped to 8 bits it was white).
        assert image.getpixel((2, 5)) == 32768
        assert image.getpixel((17, 5)) == 1000

    def test_a_palette_png_keeps_its_transparency(self):
        source = Image.new("P", (20, 20), 0)
        source.putpalette([0, 0, 0, 0, 0, 255] + [0] * 762)
        source.paste(1, (10, 0, 20, 20))
        reduced = downscale_image(_encode(source, "PNG", transparency=0))

        image = _open(reduced.data)
        assert image.format == "PNG"
        assert image.mode == "RGBA"
        assert image.getpixel((1, 5))[3] == 0
        assert image.getpixel((8, 5)) == (0, 0, 255, 255)

    def test_an_exif_rotated_photo_arrives_upright_and_without_its_tag(self):
        # Stored 80x40 with orientation 6 (shown turned 90 degrees clockwise):
        # the red top-left quarter of the stored pixels is on the upper right
        # of the upright 40x80 picture.
        stored = Image.new("RGB", (80, 40), (0, 0, 255))
        stored.paste((255, 0, 0), (0, 0, 40, 20))
        exif = Image.Exif()
        exif[_ORIENTATION] = 6
        reduced = downscale_image(_encode(stored, "JPEG", quality=95, exif=exif))

        image = _open(reduced.data)
        assert image.size == (20, 40)
        red, _, blue = image.getpixel((15, 5))
        assert red > 200 and blue < 60
        red, _, blue = image.getpixel((5, 5))
        assert red < 60 and blue > 200
        # No orientation left for a reader to apply a second time.
        assert image.getexif().get(_ORIENTATION) is None

    def test_a_bmp_stays_a_bmp(self):
        reduced = downscale_image(_encode(Image.new("RGB", (30, 10), (1, 2, 3)), "BMP"))

        assert reduced.mime == "image/bmp"
        image = _open(reduced.data)
        assert image.format == "BMP"
        assert image.size == (15, 5)

    def test_an_animated_gif_sends_its_first_frame_as_a_png(self):
        red = Image.new("RGB", (40, 20), (255, 0, 0))
        blue = Image.new("RGB", (40, 20), (0, 0, 255))
        gif = _encode(red, "GIF", save_all=True, append_images=[blue], duration=100, loop=0)

        reduced = downscale_image(gif)

        assert reduced.mime == "image/png"
        image = _open(reduced.data)
        assert image.format == "PNG"
        assert image.size == (20, 10)
        assert image.convert("RGB").getpixel((10, 5)) == (255, 0, 0)

    def test_a_webp_becomes_a_png_every_engine_decodes(self):
        source = Image.new("RGBA", (40, 20), (0, 128, 0, 255))
        source.paste((0, 0, 0, 0), (0, 0, 20, 20))
        reduced = downscale_image(_encode(source, "WEBP", lossless=True))

        assert reduced.mime == "image/png"
        image = _open(reduced.data)
        assert image.format == "PNG"
        assert image.size == (20, 10)
        assert image.getpixel((2, 5))[3] == 0
        assert image.getpixel((17, 5)) == (0, 128, 0, 255)

    def test_a_multi_picture_jpeg_sends_its_first_picture_as_a_jpeg(self):
        first = Image.new("RGB", (40, 20), (255, 0, 0))
        second = Image.new("RGB", (40, 20), (0, 0, 255))
        mpo = _encode(first, "MPO", save_all=True, append_images=[second])
        assert _open(mpo).format == "MPO"

        reduced = downscale_image(mpo)

        assert reduced.mime == "image/jpeg"
        image = _open(reduced.data)
        assert image.format == "JPEG"
        assert image.size == (20, 10)
        red, _, blue = image.getpixel((10, 5))
        assert red > 200 and blue < 60

    def test_what_pillow_cannot_read_is_not_reduced(self):
        assert downscale_image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 24) is None
        assert downscale_image(b"%PDF-1.7 not an image") is None


@pytest.mark.unit
class TestDeterminism:
    @pytest.mark.parametrize(
        "source",
        [
            pytest.param(lambda: _photo(640, 480), id="jpeg"),
            pytest.param(_half_transparent_png, id="png"),
            pytest.param(lambda: _encode(Image.new("RGB", (30, 10), (1, 2, 3)), "BMP"), id="bmp"),
        ],
    )
    def test_the_same_original_gives_the_same_bytes(self, source):
        original = source()

        first = downscale_image(original)
        second = downscale_image(original)

        assert _sha(first.data) == _sha(second.data)
        assert _sha(first.data) != _sha(original)

    def test_the_same_data_url_gives_the_same_data_url(self):
        url = _data_url(_photo(640, 480), "image/jpeg")

        assert model_image_url(url) == model_image_url(url)
        assert model_image_url(url) != url

    def test_two_processes_give_the_same_bytes(self, tmp_path):
        # The bytes a turn sends again after a restart of the backend are the
        # ones it sent before.
        original = tmp_path / "photo.jpg"
        original.write_bytes(_photo(1200, 900))
        script = (
            "import hashlib, sys\n"
            "from pathlib import Path\n"
            "from src.utils.model_images import downscale_image\n"
            "print(hashlib.sha256(downscale_image(Path(sys.argv[1]).read_bytes()).data).hexdigest())\n"
        )
        backend = Path(__file__).resolve().parents[1]

        digests = [
            subprocess.run(
                [sys.executable, "-c", script, str(original)],
                capture_output=True,
                text=True,
                cwd=backend,
                timeout=120,
                check=True,
            ).stdout.strip()
            for _ in range(2)
        ]

        assert digests[0] == digests[1] == _sha(downscale_image(original.read_bytes()).data)


@pytest.mark.unit
class TestTheDataUrl:
    def test_the_copy_carries_the_type_of_its_own_bytes(self):
        url = model_image_url(_data_url(_half_transparent_png(), "image/png"))

        mime, data = _decoded(url)
        assert mime == "image/png"
        assert _open(data).size == (32, 32)

    def test_a_gif_url_becomes_a_png_url(self):
        gif = _encode(Image.new("RGB", (8, 8), (255, 0, 0)), "GIF")

        mime, data = _decoded(model_image_url(_data_url(gif, "image/gif")))

        assert mime == "image/png"
        assert _open(data).size == (4, 4)

    @pytest.mark.parametrize(
        "url",
        [
            "data:image/png;base64,AAA",
            "data:image/png;base64,!!!not-base64!!!",
            "https://example.com/cat.png",
            "",
        ],
    )
    def test_what_cannot_be_reduced_is_sent_as_it_came(self, url):
        assert model_image_url(url) == url

    def test_valid_base64_pillow_cannot_read_is_sent_as_it_came_with_one_warning(self, caplog):
        url = _data_url(b"\x89PNG\r\n\x1a\n" + b"\x00" * 24, "image/png")

        with caplog.at_level(logging.WARNING):
            assert model_image_url(url) == url

        [record] = [r for r in caplog.records if "Image sent as it came" in r.getMessage()]
        assert record.levelno == logging.WARNING
        message = record.getMessage()
        assert "could not be reduced (UnidentifiedImageError: " in message
        assert message.isascii()
        assert "base64" not in message


@pytest.mark.unit
class TestTheUserMessage:
    def test_a_question_without_images_is_its_text(self):
        assert build_user_message("hi", None) == "hi"
        assert build_user_message("hi", []) == "hi"

    def test_every_image_part_carries_the_reduced_copy(self):
        png = _data_url(_half_transparent_png(), "image/png")
        jpeg = _data_url(_photo(100, 60), "image/jpeg")

        message = build_user_message("hi", [png, jpeg])

        assert message[0] == {"type": "text", "text": "hi"}
        assert [part["type"] for part in message[1:]] == ["image_url", "image_url"]
        sizes = [_open(_decoded(part["image_url"]["url"])[1]).size for part in message[1:]]
        assert sizes == [(32, 32), (50, 30)]

    def test_without_downscale_the_images_go_as_they_came(self):
        png = _data_url(_half_transparent_png(), "image/png")

        message = build_user_message("hi", [png], downscale=False)

        assert message[1]["image_url"]["url"] == png


# =====================================================================
# Every entry point
# =====================================================================
def _sent_images(captured: dict) -> list[str]:
    return [
        part["image_url"]["url"]
        for part in captured["user_message"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]


@pytest.mark.integration
class TestEveryEntryPoint:
    async def test_a_send_reduces_the_image_and_never_touches_the_stored_file(
        self, test_db_session, mock_llm, monkeypatch, engine, pasted_dir
    ):
        _recording(monkeypatch, "A gradient.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        image = pasted_dir / "paste-1.jpg"
        original = _photo(400, 300)
        image.write_bytes(original)

        payload = ConversationQuery(
            question="What is it?",
            images=[_data_url(original, "image/jpeg")],
            image_paths=[str(image)],
            client_turn_id=TURN_1,
        )
        events: list = []
        task, _ = _consume(service, conversation.id, payload, events)
        await asyncio.wait_for(task, 10)

        [sent] = _sent_images(captured)
        mime, data = _decoded(sent)
        assert mime == "image/jpeg"
        assert _open(data).size == (200, 150)
        assert image.read_bytes() == original

    async def test_a_regenerate_sends_the_bytes_the_first_send_sent(
        self, test_db_session, mock_llm, monkeypatch, engine, pasted_dir
    ):
        _recording(monkeypatch, "A gradient.", "Still a gradient.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        image = pasted_dir / "paste-1.png"
        original = _half_transparent_png()
        image.write_bytes(original)
        # An mtime the filesystem cannot have set by itself during the test.
        os.utime(image, ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))

        payload = ConversationQuery(
            question="What is it?",
            images=[_data_url(original, "image/png")],
            image_paths=[str(image)],
            client_turn_id=TURN_1,
        )
        events: list = []
        task, _ = _consume(service, conversation.id, payload, events)
        await asyncio.wait_for(task, 10)
        [first] = _sent_images(captured)

        # The regenerate opens the stored file and reads it again.
        await _regenerate(service, conversation.id, TURN_2)
        [again] = _sent_images(captured)

        assert _sha(_decoded(again)[1]) == _sha(_decoded(first)[1])
        assert _open(_decoded(again)[1]).size == (32, 32)
        assert image.read_bytes() == original
        assert image.stat().st_mtime_ns == 1_000_000_000_000_000_000

    async def test_a_later_turn_forwards_the_kept_copy_without_reducing_it_again(
        self, test_db_session, mock_llm, monkeypatch, engine, pasted_dir
    ):
        seen = _recording(monkeypatch, "A gradient.", "Yes.")
        monkeypatch.setattr(conversation_services, "detect_supports_vision", lambda _link: True)
        reductions: list = []
        reduce = model_images.downscale_image
        monkeypatch.setattr(
            model_images, "downscale_image", lambda data: reductions.append(1) or reduce(data)
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        original = _photo(400, 300)

        first = ConversationQuery(
            question="What is it?",
            images=[_data_url(original, "image/jpeg")],
            client_turn_id=TURN_1,
        )
        events: list = []
        task, _ = _consume(service, conversation.id, first, events)
        await asyncio.wait_for(task, 10)
        [sent] = _sent_images(captured)
        task, _ = _consume(
            service,
            conversation.id,
            ConversationQuery(question="Is it grey?", client_turn_id=TURN_2),
            events,
        )
        await asyncio.wait_for(task, 10)

        assert len(reductions) == 1
        forwarded = [
            part["image_url"]["url"]
            for message in seen[-1]
            if message.type == "human" and isinstance(message.content, list)
            for part in message.content
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        assert forwarded == [sent]
        assert _open(_decoded(forwarded[0])[1]).size == (200, 150)

    async def test_an_arena_message_is_reduced_too(self, test_db_session, mock_llm, monkeypatch):
        import src.agents.runner as agent_runner
        from src.core import config
        from src.domains.arena.schemas import ArenaQueryPayload
        from src.domains.arena.services import ArenaService
        from tests.test_arena import _FakeEngine, _fake_chat_model

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("A gradient."))
        monkeypatch.setattr("src.domains.arena.services.detect_supports_vision", lambda _link: True)
        service = ArenaService(test_db_session)
        captured = _spy_user_message(monkeypatch, service)

        original = _photo(400, 300)
        payload = ArenaQueryPayload(
            question="What is it?", images=[_data_url(original, "image/jpeg")]
        )
        [_ async for _ in service.query_llm_stream(mock_llm.id, payload)]

        [sent] = _sent_images(captured)
        assert _open(_decoded(sent)[1]).size == (200, 150)
        assert sent == model_image_url(_data_url(original, "image/jpeg"))

    async def test_an_arena_panel_without_vision_reduces_nothing(
        self, test_db_session, mock_llm, monkeypatch
    ):
        # Its runner strips the images before the call, and a panel keeps nothing.
        import src.agents.runner as agent_runner
        from src.core import config
        from src.domains.arena.schemas import ArenaQueryPayload
        from src.domains.arena.services import ArenaService
        from tests.test_arena import _FakeEngine, _fake_chat_model

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Text only."))
        monkeypatch.setattr("src.domains.arena.services.detect_supports_vision", lambda _link: None)
        reductions: list = []
        monkeypatch.setattr(model_images, "downscale_image", lambda data: reductions.append(1))
        service = ArenaService(test_db_session)
        captured = _spy_user_message(monkeypatch, service)

        url = _data_url(_photo(400, 300), "image/jpeg")
        payload = ArenaQueryPayload(question="What is it?", images=[url])
        [_ async for _ in service.query_llm_stream(mock_llm.id, payload)]

        assert _sent_images(captured) == [url]
        assert reductions == []


@pytest.mark.unit
def test_the_boot_loads_pillow_s_native_modules():
    """``import src.main`` loads ``PIL._imaging`` and ``PIL._webp``: a frozen
    build whose Pillow cannot load, or was bundled without WebP, stops at its
    start (``IMPORT_ERROR``), which the app-build smoke sees on every OS,
    instead of failing at the first image."""
    from tests.test_lazy_langchain_imports import _boot_modules

    modules = _boot_modules()
    assert "PIL._imaging" in modules
    assert "PIL._webp" in modules
    assert features.check("webp")
