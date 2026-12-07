"""Text-level guards on the PyInstaller spec.

The spec only executes under PyInstaller (it needs injected globals like
SPECPATH), so these tests assert on its text — cheap tripwires for
hidden-import regressions that otherwise only surface on a packaged build.
"""

from pathlib import Path

import pytest

SPEC = Path(__file__).parent.parent / "backend.spec"


@pytest.mark.unit
def test_spec_ships_the_gguf_package():
    # src/engines/gguf_header.py imports `gguf` in function scope only (its
    # GGML type table); the hiddenimport pins it against an analysis change.
    # Without it the CUDA engine cannot size the tensors it classifies a
    # placement with, in frozen builds (#171 was the same trap for the chat
    # template, which the header reader now reads without the package).
    text = SPEC.read_text(encoding="utf-8")
    assert '"gguf"' in text, "backend.spec must keep the 'gguf' hiddenimport (#171)"


@pytest.mark.unit
def test_spec_forces_utf8_mode():
    # PyInstaller's bootloader ignores PYTHONUTF8; UTF-8 mode must be forced
    # via the EXE's interpreter OPTIONS or frozen stdout/stderr fall back to
    # the locale code page and Unicode log lines kill the handler (#168).
    text = SPEC.read_text(encoding="utf-8")
    assert "X utf8_mode=1" in text, "backend.spec must keep the utf8_mode option (#168)"


@pytest.mark.unit
def test_spec_does_not_bundle_the_hf_to_gguf_conversion_toolchain():
    # The app only downloads pre-built quants; the HF -> GGUF conversion path
    # was removed (#408). convert_hf_to_gguf.py, llama.cpp's gguf-py tree and
    # llama-quantize must not creep back into the bundle: they were dead weight
    # and the converter pulled a second copy of `gguf` into sys.path.
    text = SPEC.read_text(encoding="utf-8")
    assert "convert*.py" not in text, "backend.spec must not bundle convert_hf_to_gguf.py (#408)"
    assert "gguf-py" not in text, "backend.spec must not bundle llama.cpp's gguf-py tree (#408)"
    assert "llama-quantize" not in text, "backend.spec must not bundle llama-quantize (#408)"
