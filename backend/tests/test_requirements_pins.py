"""Dependency-pin guard: ``transformers`` is one version wherever it is declared.

The installed versions are the locks' (test_requirements_lock.py and the
CI's ``check_backend_lock.py``); the language-detection contract under
numpy 2 is held by ``test_agent_language.py``, through the real py3langid
model. What no lock sees is a pin that differs between files of different
locks.
"""

import pytest


@pytest.mark.unit
def test_transformers_is_pinned_alike_wherever_it_is_declared():
    # macOS ships it (mac-silicon-specs.txt), the test suite imports it on every
    # OS (dev.txt) and the e5-GGUF conversion runs it (e5-gguf.txt): one version,
    # so the tests and the GGUF build exercise the one the Mac app ships.
    import re
    from pathlib import Path

    meta = Path(__file__).resolve().parents[1] / "requirements" / "meta"
    pins = {}
    for name in ("mac-silicon-specs.txt", "dev.txt", "e5-gguf.txt"):
        lines = (meta / name).read_text(encoding="utf-8").splitlines()
        (pin,) = [line for line in lines if re.match(r"transformers\b", line)]
        pins[name] = pin.strip()
    assert len(set(pins.values())) == 1, pins
    assert re.fullmatch(r"transformers==[\d.]+", pins["dev.txt"]), pins
    # base.txt (every platform) must not carry it again.
    base = (meta / "base.txt").read_text(encoding="utf-8").splitlines()
    assert not [line for line in base if re.match(r"transformers\b", line)]
