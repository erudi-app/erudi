"""The machine-readable result of a run (schema 1).

    {
      "schema": 1,
      "leg": "ubuntu-cpu", "profile": "default",
      "model": {"id": ..., "params_b": ..., "capabilities": [...]},
      "app_capabilities": [...],
      "scenarios": [
        {"id": ..., "source": "format.json", "skipped": "<reason>"},
        {"id": ..., "source": ..., "covers": ["#352"],
         "samples": [{"index": 0, "steps": [{"label", "question", "turn", "measures",
                                              "session_error"?, "outcomes": [...]}]}],
         "verdicts": [{"step", "check", "class", "status", "detail", "samples",
                       "measured", "failures", "failed_samples", "attention",
                       "alerts"}]}
      ],
      "summary": {"pass": n, "fail": n, "not_measured": n, "alert": n,
                  "nothing_ran": bool}
    }

`summary` counts verdicts; `nothing_ran` is true when no scenario ran (every one
skipped, or none given), a run that judged nothing, which its caller counts
red. The result only says what was observed: whether a failing verdict blocks
anything is not the engine's decision.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .checks import FAIL, NOT_MEASURED, PASS
from .context import RunContext

RESULT_SCHEMA = 1
# The verdict of an `alert` check (G1) whose samples differed: never a failure.
ALERT_STATUS = "alert"


def build_result(run: RunContext, entries: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {PASS: 0, FAIL: 0, NOT_MEASURED: 0, ALERT_STATUS: 0}
    for entry in entries:
        for verdict in entry.get("verdicts", []):
            summary[verdict["status"]] += 1
    # Every scenario skipped (or none given): the run judged nothing at all.
    summary["nothing_ran"] = not any("verdicts" in entry for entry in entries)
    return {
        "schema": RESULT_SCHEMA,
        "leg": run.leg,
        "profile": run.profile,
        "model": {
            "id": run.model.id,
            "params_b": run.model.params_b,
            "capabilities": sorted(run.model.capabilities),
        },
        "app_capabilities": sorted(run.app_capabilities),
        "scenarios": entries,
        "summary": summary,
    }


def write_result(result: dict[str, Any], path: Path | str) -> Path:
    """Write the result as UTF-8 JSON, creating its folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
