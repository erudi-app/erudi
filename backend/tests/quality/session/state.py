"""The session's record: `<folder>/session.json` and the runs' results.

    <folder>/
      session.json          leg, data root, backend command, runs (one per
                            backend start: profile, state, port, stop outcome),
                            provisioned models, infra causes, defects
      root/                 ERUDI_DATA_ROOT of every backend start
        pinned/<model>/     the pinned weights (outside root/data/models)
      run-<n>.json          what the supervisor of start n reports
      backend-<n>.log       the backend's stdout (events and log lines)
      supervisor-<n>.log    the supervisor's own output
      results/<profile>/<model>/<run>.started   a run began
      results/<profile>/<model>/<run>.json      its result (engine/report.py)

Each command of the session CLI reads it, does its step, and writes it back.
"""

from __future__ import annotations

import json
import os
import secrets
import time
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..engine import (
    ModelInfo,
    RunContext,
    Scenario,
    Session,
    read_gguf_control_tokens,
    read_tokenizer_special_tokens,
    run_scenarios,
    write_result,
)
from .api import BackendApi, LiveSession
from .launcher import check_root

SCHEMA = 1
LIVE_STATES = frozenset({"starting", "ready", "stopping"})


SESSION_TOKEN_FILE = "session-token"


class SessionTokenMissing(RuntimeError):
    """A session created before its backends required a token (#89)."""


def _write_private(path: Path, text: str) -> None:
    """Write `text` to a new file only its owner can read (0600 on POSIX)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as handle:
        handle.write(text + "\n")


def write_json(path: Path, data: Any) -> None:
    """Write atomically: a reader sees the old file or the new one, whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for attempt in range(50):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            # Windows refuses the replace while a reader holds the file open.
            if attempt == 49:
                raise
            time.sleep(0.05)


def read_json(path: Path) -> Any:
    """The file's JSON, or None when it is absent."""
    for attempt in range(50):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.05)  # Windows: the writer is replacing it


class SessionState:
    def __init__(self, folder: Path, data: dict[str, Any]):
        self.folder = Path(folder)
        self.data = data

    @staticmethod
    def path(folder: Path) -> Path:
        return Path(folder) / "session.json"

    @staticmethod
    def token_path(folder: Path) -> Path:
        """The session token's file: beside session.json, not in it, since the
        workflow uploads the session's JSON files."""
        return Path(folder) / SESSION_TOKEN_FILE

    @classmethod
    def exists(cls, folder: Path) -> bool:
        return cls.path(folder).is_file()

    @classmethod
    def create(cls, folder: Path, *, leg: str, backend_argv: list[str]) -> SessionState:
        check_root(Path(folder).absolute() / "root")  # before anything is written
        folder = Path(folder).resolve()
        root = folder / "root"
        check_root(root)
        root.mkdir(parents=True, exist_ok=True)
        _write_private(cls.token_path(folder), secrets.token_urlsafe(32))
        state = cls(
            folder,
            {
                "schema": SCHEMA,
                "leg": leg,
                "root": str(root),
                "backend_argv": list(backend_argv),
                "runs": [],
                "models": {},
                "infra": [],
                "defects": [],
            },
        )
        state.save()
        return state

    @classmethod
    def load(cls, folder: Path) -> SessionState:
        folder = Path(folder).resolve()
        data = read_json(cls.path(folder))
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise FileNotFoundError(f"no quality session in {folder}")
        return cls(folder, data)

    def save(self) -> None:
        write_json(self.path(self.folder), self.data)

    @property
    def leg(self) -> str:
        return self.data["leg"]

    @property
    def session_token(self) -> str:
        """The token every backend of this session requires (#89): minted
        when the session is created, handed to each backend in
        ERUDI_SESSION_TOKEN and presented by every client of the session."""
        try:
            return self.token_path(self.folder).read_text(encoding="ascii").strip()
        except FileNotFoundError:
            raise SessionTokenMissing(
                f"the quality session in {self.folder} was created before the session "
                "token its backends now require: `stop` it, then `start` a new session"
            ) from None

    def api(self, url: str, timeout: float | None = None) -> BackendApi:
        """A client of this session's backend at `url`, carrying its token."""
        if timeout is None:
            return BackendApi(url, session_token=self.session_token)
        return BackendApi(url, timeout=timeout, session_token=self.session_token)

    @property
    def root(self) -> Path:
        return Path(self.data["root"])

    def current_run(self) -> dict[str, Any] | None:
        return self.data["runs"][-1] if self.data["runs"] else None

    def add_defect(self, stage: str, kind: str, detail: str, **extra: Any) -> None:
        self.data["defects"].append({"stage": stage, "kind": kind, "detail": detail, **extra})

    def add_infra(self, stage: str, detail: str, **extra: Any) -> None:
        self.data["infra"].append({"stage": stage, "detail": detail, **extra})

    # ---- results -----------------------------------------------------------

    def _result_path(self, profile: str, model: str, run_id: str, suffix: str) -> Path:
        return self.folder / "results" / profile / model / f"{run_id}{suffix}"

    def record_started(self, profile: str, model: str) -> str:
        """Mark a run as begun and return its id: every run of a (model,
        profile) pair keeps its own files, none overwrites another."""
        run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
        path = self._result_path(profile, model, run_id, ".started")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(run_id + "\n", encoding="utf-8")
        return run_id

    def record_result(
        self, profile: str, model: str, run_id: str, result: Mapping[str, Any]
    ) -> None:
        write_result(dict(result), self._result_path(profile, model, run_id, ".json"))

    def collect_runs(self) -> list[dict[str, Any]]:
        """Every run recorded: started, its result (None when it never came),
        and why a result could not be read."""
        runs = []
        base = self.folder / "results"
        names = sorted(
            {
                (p.parent.parent.name, p.parent.name, p.stem)
                for p in base.glob("*/*/*")
                if p.suffix in (".started", ".json")
            }
        )
        for profile, model, run_id in names:
            started = self._result_path(profile, model, run_id, ".started").is_file()
            result, error = None, None
            path = self._result_path(profile, model, run_id, ".json")
            if path.is_file():
                try:
                    result = json.loads(path.read_text(encoding="utf-8"))
                except ValueError as exc:
                    error = f"unreadable result: {exc}"
                if result is not None and not isinstance(result, dict):
                    result, error = None, "the result is not a JSON object"
            runs.append(
                {
                    "profile": profile,
                    "model": model,
                    "run_id": run_id,
                    "started": started,
                    "result": result,
                    "error": error,
                }
            )
        return runs

    # ---- the model under test ----------------------------------------------

    def model_info(self, key: str) -> ModelInfo:
        """The engine's view of a provisioned model; its control tokens read
        from the pinned weights (a GGUF header, or an MLX `tokenizer.json`).

        Its capabilities are the matrix's, but `tools` and `vision` only when
        the app granted them to the row (`row_capabilities`, read after the
        provisioning): a row the app does not route tool turns to (the pin
        path computes no capability) is not given the scenarios that need
        tools, and says why in the result ("model lacks ['tools']")."""
        model = self.data["models"][key]
        granted = model.get("row_capabilities") or {}
        withheld = set()
        if not (
            granted.get("supports_tools") is True and granted.get("supports_tools_wire") is True
        ):
            withheld.add("tools")
        if granted.get("supports_vision") is not True:
            withheld.add("vision")
        folder = Path(model["link"])
        weights = [
            name
            for name in model["files"]
            if name.endswith(".gguf") and not Path(name).name.startswith("mmproj")
        ]
        if weights:
            tokens = read_gguf_control_tokens(folder / sorted(weights)[0])
        elif (folder / "tokenizer.json").is_file():
            tokens = read_tokenizer_special_tokens(folder / "tokenizer.json")
        else:
            tokens = frozenset()
        return ModelInfo(
            id=key,
            params_b=float(model["params_b"]),
            capabilities=frozenset(model["capabilities"]) - withheld,
            special_tokens=frozenset(tokens),
            declared_capabilities=frozenset(model["capabilities"]),
        )

    def infra_models(self) -> set[str]:
        """The models the infrastructure kept out of the session."""
        return {cause["model"] for cause in self.data.get("infra") or [] if cause.get("model")}

    def kb_cache(self) -> dict[str, int]:
        """The knowledge-base assistants built on the current backend start,
        by "<model row>|<documents>": the runs of one start (one per N1 test)
        build each once."""
        run = self.current_run()
        index = str(run.get("index")) if run else "none"
        return self.data.setdefault("kb_assistants", {}).setdefault(index, {})

    def other_rows(self, key: str) -> dict[str, int]:
        """The row ids of the other models the session provisioned, by key."""
        return {
            other: entry["row_id"]
            for other, entry in self.data["models"].items()
            if other != key and isinstance(entry, dict) and entry.get("row_id") is not None
        }


def run_model(
    state: SessionState,
    key: str,
    scenarios: Iterable[Scenario],
    *,
    session: Session | None = None,
    model: ModelInfo | None = None,
    app_capabilities: frozenset[str] = frozenset(),
    duration_medians: Mapping[tuple[str, str], float] | None = None,
    goldens: Mapping[tuple[str, str], tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Play the scenarios on one provisioned model under the current profile,
    and record the run: started first, its result after. A run that dies in
    between leaves its start without a result, which the status counts red.
    `goldens` are the sentinel outputs recorded for this leg and model, per
    (scenario id, step label) (G1)."""
    run = state.current_run()
    if run is None or run.get("state") != "ready":
        raise RuntimeError("no backend ready in this session")
    if state.data.get("aborted"):
        raise RuntimeError(f"the session's run was aborted: {state.data['aborted']}")
    if session is None:
        model_entry = state.data["models"][key]
        session = LiveSession(
            state.api(run["url"]),
            model_entry["row_id"],
            model_dir=Path(model_entry["link"]),
            log_dir=state.folder,
            others=state.other_rows(key),
            infra_models=state.infra_models(),
            kb_cache=state.kb_cache(),
        )
    context = RunContext(
        leg=state.leg,
        model=model or state.model_info(key),
        profile=run["profile"],
        app_capabilities=app_capabilities,
        duration_medians=dict(duration_medians or {}),
        goldens=dict(goldens or {}),
    )
    run_id = state.record_started(run["profile"], key)
    result = run_scenarios(scenarios, session, context)
    state.record_result(run["profile"], key, run_id, result)
    state.save()  # the knowledge bases this run built, for the next runs
    aborted = result["summary"].get("aborted")
    if aborted:
        # A backend gone silent: no later run starts on this session, and the
        # status says why (GATE_RED).
        state.data["aborted"] = f"{aborted} ({key}, {run['profile']})"
        state.save()
    return result
