# -*- mode: python ; coding: utf-8 -*-
"""
Erudi Backend - PyInstaller spec for macOS Apple Silicon (arm64)

Bundles the FastAPI backend with MLX inference support into a
one-directory executable at backend/dist/backend/.

Prerequisites:
    cd backend
    venv/bin/pip install pyinstaller
    venv/bin/pyinstaller backend-mac-silicon.spec

Output:
    backend/dist/backend/backend   <- spawned by Electron main.js

The bundle root (dist/backend/) is set as ROOT_DIR by run.py, so all
relative paths (data/) resolve correctly at runtime.
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

spec_root = Path(SPECPATH)  # resolves to backend/

# ── Collected data / binaries ─────────────────────────────────────────────────
datas = []
binaries = []
hiddenimports = []

# transformers: tokenizer configs, model cards, generation configs
datas += collect_data_files("transformers")

# tqdm: locale data
datas += collect_data_files("tqdm")

# filelock (used by transformers / huggingface_hub)
datas += collect_data_files("filelock")

# py3langid: the language-ID model (model.plzma) ships as package data and is
# loaded by src/agents/language.py at runtime. Without it, the systematic KB
# path (build_kb_context_block -> detect_language) dies with
# FileNotFoundError: .../py3langid/data/model.plzma.
datas += collect_data_files("py3langid")

# Alembic migration scripts (#96): the startup runner resolves script_location to
# ROOT_DIR/alembic and the config to ROOT_DIR/alembic.ini. In the frozen build
# ROOT_DIR is the bundle root (sys._MEIPASS), so ship the whole alembic/ tree and
# alembic.ini there. Alembic reads these from the filesystem (not as Python package
# data), so they must be bundled as datas, structure preserved.
_alembic_dir = spec_root / "alembic"
for _af in _alembic_dir.rglob("*"):
    if _af.is_file() and "__pycache__" not in _af.parts:
        datas.append((str(_af), str(Path("alembic") / _af.relative_to(_alembic_dir).parent)))
datas.append((str(spec_root / "alembic.ini"), "."))
# Offline base-model fallback catalog: seed.load_base_models_fallback() reads it at
# ROOT_DIR/src/database/base_models_fallback.json on first boot (placeholder before
# the background HF refresh). Bundle it preserving that path, else boot can't seed.
datas.append((str(spec_root / "src" / "database" / "base_models_fallback.json"), "src/database"))
# The e5 tokenizer frozen in the repository: KB chunking and retrieval count
# tokens with it, reading it at ROOT_DIR/src/ingestion/e5_tokenizer.json.gz.
datas.append((str(spec_root / "src" / "ingestion" / "e5_tokenizer.json.gz"), "src/ingestion"))
# The built-in skills, with their licences: src/skills/library.py reads them at
# ROOT_DIR/src/skills/bundled, and the shell mounts them from there.
_bundled_skills = spec_root / "src" / "skills" / "bundled"
for _sf in _bundled_skills.rglob("*"):
    if _sf.is_file() and not _sf.name.startswith("."):
        datas.append((str(_sf), str(_sf.relative_to(spec_root).parent)))

# Build-time catalog snapshot (#112): the full resolved remote catalog for this
# engine format, so first boot loads it instantly (zero HF calls). The macOS bundle
# uses the MLX snapshot. Guarded: a missing snapshot just falls back to the offline
# JSON instead of breaking the build.
# Its version, written beside it by scripts/dev/pull_catalog.py, says whether a catalog
# the app saved since is newer (src/database/catalog_store.py).
for _catalog_file in ("catalog_snapshot_mlx.json", "catalog_snapshot_version.json"):
    if (spec_root / "src" / "database" / _catalog_file).exists():
        datas.append((str(spec_root / "src" / "database" / _catalog_file), "src/database"))
# Alembic loads its dialect ddl (alembic.ddl.postgresql) and other submodules
# dynamically — collect them so the startup migration runs in the frozen build.
hiddenimports += collect_submodules("alembic")

# ── MLX: Apple Silicon inference framework ────────────────────────────────────
# collect_all captures compiled .so extensions, Metal shader kernels, and
# Python submodules that static analysis misses.
tmp_ret = collect_all("mlx")
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

tmp_ret = collect_all("mlx_vlm")
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

# mlx_vlm loads the per-architecture model module by NAME at runtime
# (mlx_lm.utils._get_classes -> import mlx_lm.models.<arch>, e.g.
# gemma3_text), which static analysis misses. collect_all pulls every
# mlx_lm.models.* submodule so any downloaded model's arch resolves.
tmp_ret = collect_all("mlx_lm")
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

# mlx-vlm 0.6.13 imports mlx_audio EAGERLY at server import time
# (mlx_vlm/server/audio.py: from mlx_audio.audio_io import read) - the 0.6.2-era
# exclusion made the frozen child crash before ready (#273 packaged smoke).
# 17 MB; collect_all also grabs its audio-codec binaries.
tmp_ret = collect_all("mlx_audio")
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

# ── pgserver: bundle the embedded PostgreSQL binaries (pginstall/bin) ──────────
# The hiddenimport alone ships the Python module but NOT the postgres binaries it
# spawns; without this the frozen backend dies at startup with
# "No such file or directory: .../pgserver/pginstall/bin".
tmp_ret = collect_all("pgserver")
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

# ── Shell tool: bashkit + send2trash ──────────────────────────────────────────
# bashkit is a native abi3 extension. Its deepagents and pydantic_ai adapters
# import frameworks the app does not ship, so they are left out (its langchain
# adapter imports langchain_core and pydantic only, both shipped).
_bashkit_optional = ("bashkit.deepagents", "bashkit.pydantic_ai")
tmp_ret = collect_all(
    "bashkit",
    filter_submodules=lambda name: name not in _bashkit_optional,
    exclude_datas=["deepagents.py", "pydantic_ai.py"],
)
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
# send2trash picks its implementation when it is imported; these are the ones the
# shipped packages can load (no pyobjc, no pywin32, no gi).
hiddenimports += [
    # run.py imports it in a function (the --bashkit-probe mode).
    "src.core.bashkit_probe",
    "src.shell.probe",
    "src.mcp_client.probe",
    "bashkit._bashkit",
    "send2trash",
    "send2trash.mac.legacy",
]

# ── The system's credential store ─────────────────────────────────────────────
# src/core/secret_store.py imports the backend of its own system in a function,
# and never through keyring's discovery, which reads package metadata.
hiddenimports += ["keyring.backends.macOS"]

# ── MCP client ────────────────────────────────────────────────────────────────
# mcp.server.fastmcp, which the adapters import, reads mcp's version from its
# metadata when it is imported.
datas += copy_metadata("mcp")

# ── Build flags: a smoke (test) build or a release ────────────────────────────
# pyi_build_flags compiles `_erudi_build_flags` (SMOKE_BUILD) into the PYZ:
# True only when the build environment carries ERUDI_SMOKE_BUILD=1, which
# app-build-smoke.yml sets and release.yml pins to 0. A release also leaves
# src.seams, the package reserved for seam code, out of the analysis. The
# frozen backend reads the constant, never the variable
# (src/core/build_flags.py). PyInstaller runs a spec through exec() and does
# not put its directory on sys.path, so the helper beside it is reached
# explicitly.
if str(spec_root) not in sys.path:
    sys.path.insert(0, str(spec_root))
from pyi_build_flags import check_collected_flags_module, prepare_build_flags

_build_flags = prepare_build_flags(workpath)
print(f"[backend-mac-silicon.spec] SMOKE_BUILD={_build_flags.smoke}")
hiddenimports += _build_flags.hiddenimports

# ── Analysis ──────────────────────────────────────────────────────────────────
a = Analysis(
    ["run.py"],
    # The generated build-flags module lives in the work path, not in backend/,
    # and its directory comes first so no stray copy elsewhere can win.
    pathex=[_build_flags.module_dir, str(spec_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + [
        # ── uvicorn internals (loaded via importlib, missed by static analysis)
        "uvicorn.logging",
        "uvicorn.loops",
        "uvicorn.loops.auto",
        "uvicorn.loops.asyncio",
        "uvicorn.protocols",
        "uvicorn.protocols.http",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.http.h11_impl",
        "uvicorn.protocols.http.httptools_impl",
        "uvicorn.protocols.websockets",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.protocols.websockets.websockets_impl",
        "uvicorn.lifespan",
        "uvicorn.lifespan.off",
        "uvicorn.lifespan.on",
        # ── SQLAlchemy dialect (loaded by string at connect time)
        "sqlalchemy.dialects.postgresql",
        "sqlalchemy.dialects.postgresql.psycopg",
        "sqlalchemy.ext.asyncio",
        # ── Starlette / FastAPI internals
        "starlette.routing",
        "starlette.responses",
        "starlette.requests",
        "starlette.middleware.cors",
        "starlette.middleware.base",
        # ── Pydantic v2
        "pydantic",
        "pydantic.v1",
        "pydantic_core",
        # ── Async I/O helpers
        "anyio",
        "anyio._backends._asyncio",
        "anyio._backends._trio",
        "sniffio",
        "h11",
        "exceptiongroup",
        # ── Our own modules (some loaded dynamically via BaseEngine.get_engine)
        "src.main",
        "src.core.api",
        "src.core.build_flags",
        "src.core.config",
        "src.core.exceptions",
        "src.core.logging",
        "src.core.health",
        "src.database.core",
        "src.database.seed",
        "src.entities.Conversation",
        "src.entities.DownloadJob",
        "src.entities.HardwareProfile",
        "src.entities.KBJob",
        "src.entities.KnowledgeBase",
        "src.entities.Llm",
        "src.entities.Message",
        "src.entities.StartupVariables",
        "src.engines.base_engine",
        "src.engines.base_chat_server_engine",
        "src.engines.base_llama_cpp_engine",
        "src.engines.mlx_engine",
        "src.engines._mlx_vlm_server_runner",  # picklable target for mp.Process spawning mlx_vlm.server
        "src.engines.mlx_child_log",  # the child redirects its own stdout/stderr through it
        "mlx_vlm.server",  # imported lazily inside the runner (uvicorn loads "mlx_vlm.server:app")
        "mlx_vlm.server.app",  # the FastAPI app object uvicorn imports by string
        "mlx_vlm.server.cli",  # main() entrypoint the runner calls
        "src.engines.cpu_engine",
        "src.launcher",
        "src.launcher.runtime_paths",
        "src.utils.hf_model_metadata",
        "src.utils.kb_utils",
        "src.utils.prompt_utils",
        "src.domains.conversations.endpoints",
        "src.domains.conversations.repository",
        "src.domains.conversations.services",
        "src.domains.conversations.schemas",
        "src.agents.checkpoint",
        "src.agents.model_factory",
        "src.agents.prompts",
        "src.agents.runner",
        "src.agents.middleware",
        "src.agents.kb_mode",
        "src.agents.tools",
        # LangChain/LangGraph dynamic imports not always caught by static analysis.
        # The agent stack below is imported at FUNCTION scope only (#160 lazy
        # imports) — pinned explicitly so the first chat turn of a frozen build
        # can never lose it to an analysis change.
        "langchain.agents",
        "langchain.agents.middleware",
        "langchain.tools",
        "langchain_core.messages",
        "langchain_core.tools",
        "langchain_openai",
        # The Anthropic-compatible providers' client, imported at the first cloud turn.
        "langchain_anthropic",
        # The MCP client, imported at FUNCTION scope only (src/mcp_client).
        "langchain_mcp_adapters.tools",
        "mcp.client.auth",
        "mcp.client.session",
        "mcp.client.streamable_http",
        "jsonschema",
        # Ingestion splitters: imported at FUNCTION scope only (#160 lazy
        # imports, src/ingestion/chunking.py) — pinned for the same reason.
        "langchain_text_splitters",
        "langgraph.checkpoint.postgres",
        "langgraph.checkpoint.postgres.aio",
        "psycopg",
        "psycopg.pq",
        "psycopg_binary",
        "psycopg_pool",
        "pgserver",
        "langchain_postgres",
        "src.domains.hardware.endpoints",
        "src.domains.hardware.repository",
        "src.domains.hardware.services",
        "src.domains.hardware.schemas",
        "src.domains.knowledge_base.endpoints",
        "src.domains.knowledge_base.repository",
        "src.domains.knowledge_base.services",
        "src.domains.knowledge_base.schemas",
        "src.domains.llms.endpoints",
        "src.domains.llms.repository",
        "src.domains.llms.services",
        "src.domains.llms.schemas",
        "src.domains.startup.endpoints",
        "src.domains.startup.repository",
        "src.domains.startup.schemas",
        # ── ML / inference
        "numpy",
                "transformers",
        "huggingface_hub",
        "tokenizers",
        # Document parsers: imported at FUNCTION scope only (the extractors in
        # src/ingestion/extractors, #621) -- pinned for the same reason as the
        # #160 imports. lxml.etree is python-docx's XML core.
        "pypdf",
        "docx",
        "docx.table",
        "openpyxl",
        "lxml",
        "lxml.etree",
        "tqdm",
        "requests",
        "httpx",
        # ── stdlib occasionally missed by PyInstaller
        "multiprocessing",
        "multiprocessing.util",
        "multiprocessing.managers",
        "asyncio",
        "importlib_metadata",
        "email.mime.multipart",
        "email.mime.text",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(spec_root / "pyi_rth_libpq.py")],
    excludes=[
        # Windows-only / CUDA-only — not present on macOS
        "pynvml",
        "asyncio.windows_events",
        # llama-cpp is used for Windows inference only
        "llama_cpp",
        # Heavy GUI / data science packages not used at runtime
        "matplotlib",
        "IPython",
        "jupyter",
        "notebook",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "tkinter",
        "_tkinter",
        "cv2",
        "wx",
        # Test tooling
        "pytest",
        "black",
        "ruff",
        "mypy",
        # Training / quantization packages not used at inference runtime
        "bitsandbytes",
        "llmcompressor",
        "compressed_tensors",
        # No torch in the app (the KB embeddings run in a child process): kept
        # out even when a dev venv still carries them.
        "torch",
        "torchvision",
        "torchaudio",
        "sentence_transformers",
        "sklearn",
        # bashkit's optional adapters (see "Shell tool" above).
        *_bashkit_optional,
        # The seam packages, in a release only (see "Build flags" above).
        *_build_flags.excludes,
    ],
    # python-docx opens its default parts (styles, settings, header, footer,
    # comments) through <docx/parts>/../templates/. "pyz" alone leaves no
    # docx/parts/ directory on disk, so a .docx saved without a styles part
    # (TextEdit) fails with ENOENT on macOS and Linux (#705); only Windows
    # normalises the `..` lexically. "pyz+py" adds the sources.
    module_collection_mode={"docx": "pyz+py"},
    noarchive=False,
    optimize=0,
)

# Fails the build unless the PYZ gets the generated build-flags module, and
# no other `_erudi_build_flags.py` found on the way.
check_collected_flags_module(a.pure, _build_flags)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,          # UPX breaks Metal/MLX binaries on macOS
    console=True,       # Must be True: Electron reads stdout JSON events
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch="arm64",
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="backend",
)
