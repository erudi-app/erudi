"""Whether a pull request can make the Hugging Face mock drift from the Hub.

Usage:
    git diff --name-only <base> <head> > changed.txt
    git diff <base> <head> -- backend/requirements > requirements.diff
    python scripts/ci/hf_surface.py changed.txt requirements.diff

Prints ``hf=true`` or ``hf=false`` (the line the `paths` job of
`.github/workflows/quality.yml` appends to ``$GITHUB_OUTPUT``). The
`hf-mock-contract` job, which holds `tools/inference-mock/hf_mock_server.py`
to the real Hub, runs on a pull request only when this says true: a line
added or removed in `backend/requirements/` that names `huggingface_hub` (a
version bump, a lock regenerated with a new one), or a change to the mock,
its contract test or this script. Standard library only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HF_SURFACE = (
    "tools/inference-mock/hf_mock_server.py",
    "backend/tests/contract/test_hf_mock_contract.py",
    "scripts/ci/hf_surface.py",
)

_HUB_PACKAGE = re.compile(r"huggingface[_-]hub", re.IGNORECASE)


def decide(changed_paths, requirements_diff: str) -> bool:
    if any(path.strip() in HF_SURFACE for path in changed_paths):
        return True
    for line in requirements_diff.splitlines():
        if line.startswith(("+++", "---")):
            continue
        if line[:1] in "+-" and line[:1] and _HUB_PACKAGE.search(line):
            return True
    return False


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    changed = Path(argv[0]).read_text(encoding="utf-8").splitlines()
    diff = Path(argv[1]).read_text(encoding="utf-8")
    print(f"hf={'true' if decide(changed, diff) else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
