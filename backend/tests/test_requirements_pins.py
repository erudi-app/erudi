"""Dependency-pin guard for the mlx-vlm swap bumps.

The swap moves the MLX engine onto ``mlx-vlm``, which forces ``numpy`` to
2.x and therefore ``py3langid`` to 0.3.x (0.3.0 declares ``numpy>=2``).
The ``numpy`` pin lives in the shared ``base.txt``, so the bump reaches
*every* platform's CI, not just macOS. These tests run on the CPU/Ubuntu
job: they fail loudly if numpy 2 is not the installed version, or if
``transformers`` drifts between the files that declare it. The
language-detection contract under numpy 2 is held by
``test_agent_language.py``, through the real py3langid model.
"""

import pytest


@pytest.mark.unit
def test_numpy_is_2x():
    import numpy as np

    assert int(np.__version__.split(".")[0]) >= 2, np.__version__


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
