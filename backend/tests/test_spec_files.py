"""Guard the PyInstaller specs against an mlx-vlm/mlx_lm regression.

The MLX bundle must collect `mlx_vlm` and hidden-import the mlx-vlm runner +
server, with no `mlx_lm.server` / `_mlx_server_runner` left behind. These
specs are only exercised at build time, so this text guard is the only
automated check that the swap reached them.
"""

import pathlib
import re
import shutil

import pytest

_BACKEND = pathlib.Path(__file__).resolve().parents[1]


def _read(name: str) -> str:
    path = _BACKEND / name
    if not path.exists():
        # Some specs (e.g. the CPU variant) are gitignored / build-time only.
        pytest.skip(f"{name} not present in this checkout")
    return path.read_text(encoding="utf-8")


@pytest.mark.unit
def test_mac_silicon_spec_collects_mlx_vlm():
    spec = _read("backend-mac-silicon.spec")
    assert 'collect_all("mlx_vlm")' in spec
    assert "src.engines._mlx_vlm_server_runner" in spec
    assert '"mlx_vlm.server"' in spec
    assert "_mlx_server_runner" not in spec
    assert '"mlx_lm.server"' not in spec


@pytest.mark.unit
def test_mac_silicon_spec_excludes_unused_heavy_deps():
    # Lazy mlx-vlm deps that the inference / vision-input path never imports.
    spec = _read("backend-mac-silicon.spec")
    assert '"cv2"' in spec
    assert '"mlx_audio"' in spec


@pytest.mark.unit
@pytest.mark.parametrize("name", ["backend-mac-silicon.spec", "backend.spec"])
def test_specs_bundle_no_torch(name):
    # The KB embeddings run in a child process on every platform: no spec
    # collects torch or sentence-transformers, and each excludes them so a dev
    # venv that still carries them cannot leak them into a bundle.
    spec = _read(name)
    assert 'collect_data_files("torch"' not in spec
    assert 'collect_data_files("sentence_transformers")' not in spec
    assert "_cuda_fragments" not in spec
    for module in ("torch", "sentence_transformers", "sklearn"):
        assert f'"{module}",' in spec


def _list_block(spec: str, opening: str, closing: str = "\n]") -> str:
    """The text of the list literal that ``opening`` starts in a spec."""
    start = spec.index(opening)
    return spec[start : spec.index(closing, start)]


@pytest.mark.unit
def test_llama_cpp_bundles_leave_transformers_out():
    # Nothing in the Windows and Linux app imports transformers, and
    # langchain_text_splitters tries it at the first KB chunking, where its
    # import would read the ~1,400 sources its PyInstaller hook writes into the
    # bundle (#820). backend.spec (which backend-cpu.spec
    # executes) neither collects nor hidden-imports it, and excludes it on the
    # llama.cpp platforms so a dev venv that carries it cannot leak it in.
    spec = _read("backend.spec")
    assert 'collect_data_files("transformers")' not in spec
    assert '"transformers"' not in _list_block(spec, "_hidden_common = [")
    assert '"transformers",' in _list_block(spec, "_excludes_llamacpp = [")
    assert "backend.spec" in _read("backend-cpu.spec")


@pytest.mark.unit
def test_mac_silicon_spec_still_bundles_transformers():
    # mlx_vlm and the MLX engine's tokenizer load (src/engines/mlx_engine.py)
    # import it on macOS.
    spec = _read("backend-mac-silicon.spec")
    assert 'collect_data_files("transformers")' in spec
    hidden = _list_block(spec, "hiddenimports=hiddenimports + [", "\n    ],")
    assert '"transformers",' in hidden
    excludes = _list_block(spec, "excludes=[", "\n    ],")
    assert '"torch",' in excludes  # the slice is the excludes list
    assert '"transformers"' not in excludes


@pytest.mark.unit
def test_all_specs_bundle_py3langid_data():
    # The systematic KB path (detect_language) is shared across platforms, so
    # every spec must collect py3langid's model data (packaging bug 6).
    for name in ("backend-mac-silicon.spec", "backend.spec"):
        spec = _read(name)
        assert 'collect_data_files("py3langid")' in spec, name


@pytest.mark.unit
def test_all_specs_collect_pgserver_binaries():
    # pgserver's embedded postgres binaries must be collected on every platform,
    # else the frozen backend dies at startup (packaging bug 1).
    for name in ("backend-mac-silicon.spec", "backend.spec"):
        spec = _read(name)
        assert 'collect_all("pgserver")' in spec, name


@pytest.mark.unit
def test_all_specs_bundle_alembic_migrations():
    # The startup migration reads alembic.ini + alembic/versions from the
    # filesystem (ROOT_DIR == bundle root when frozen), so every shipping spec must
    # bundle the alembic tree and collect alembic's dynamically-loaded submodules.
    for name in ("backend-mac-silicon.spec", "backend.spec"):
        spec = _read(name)
        assert 'spec_root / "alembic"' in spec, name
        assert "alembic.ini" in spec, name
        assert 'collect_submodules("alembic")' in spec, name


@pytest.mark.unit
def test_all_specs_pin_lazy_langchain_stacks():
    # The agent LangChain stack (deferred to the first turn) and the ingestion
    # splitter stack (deferred to KB ingestion time) are imported at FUNCTION
    # scope only (#160 lazy imports). PyInstaller's bytecode scan still sees
    # function-level imports today, but these hiddenimports pin the deferred
    # dependencies of a frozen build against any analysis change.
    needed = (
        '"langchain.agents"',
        '"langchain.agents.middleware"',
        '"langchain.tools"',
        '"langchain_core.messages"',
        '"langchain_core.tools"',
        '"langchain_openai"',
        '"langchain_anthropic"',
        '"langchain_text_splitters"',
        '"langchain_mcp_adapters.tools"',
        '"mcp.client.auth"',
        '"mcp.client.session"',
        '"mcp.client.streamable_http"',
        '"jsonschema"',
        'copy_metadata("mcp")',
        '"src.agents.middleware"',
        '"src.agents.kb_mode"',
        '"src.agents.tools"',
    )
    for name in ("backend-mac-silicon.spec", "backend.spec"):
        spec = _read(name)
        for entry in needed:
            assert entry in spec, f"{name} must hidden-import {entry} (#160)"


@pytest.mark.unit
@pytest.mark.parametrize("name", ["backend.spec", "backend-mac-silicon.spec", "backend-cpu.spec"])
def test_no_spec_hidden_imports_pkg_resources(name):
    # Nothing in the backend or its runtime dependencies imports it, and a
    # build environment whose setuptools no longer ships it turned the entry
    # into `ERROR: Hidden import 'pkg_resources' not found` in the build log.
    assert not re.search(r"[\"']pkg_resources[\"']", _read(name))


@pytest.mark.unit
def test_cpu_spec_excludes_mlx_vlm(tmp_path, monkeypatch):
    # The CPU spec's own ERUDI_EXTRA_EXCLUDES keeps mlx_vlm out on every build
    # OS. Built as if on macOS, where the template's llama.cpp excludes do not
    # apply, so only the CPU spec's entry can put it there.
    import sys

    monkeypatch.setattr(sys, "platform", "darwin")
    analysis = _exec_spec("backend-cpu.spec", tmp_path, monkeypatch, smoke=False)
    assert "mlx_vlm" in analysis.kwargs["excludes"]
    assert "mlx_lm" not in _read("backend-cpu.spec")


@pytest.mark.unit
def test_backend_spec_fails_the_build_when_the_inference_binary_is_missing():
    """A release without llama-server is an app that cannot infer at all.

    The spec used to only `warnings.warn` when the artifact directory was
    absent, so a silently failed llama build would still produce a bundle and
    still publish. Nothing downstream checked, so the defect would surface as
    "the app does nothing" on a user's machine. The collection helper raises
    (tests/test_pyi_llama_artifacts.py); the spec must hand it the opt-out
    rather than swallow the error.
    """
    spec = _read("backend.spec")
    assert "warnings.warn" not in spec, "a missing inference binary must fail the build, not warn"
    assert "collect_llama_artifacts(" in spec
    # The boot-only smoke build legitimately has no llama-server, so there is
    # one explicit, named opt-out - and it has to be spelled out in the
    # workflow that uses it rather than being the default.
    assert "ERUDI_ALLOW_MISSING_INFERENCE_BINARY" in spec
    assert "except RuntimeError" not in spec


@pytest.mark.unit
def test_smoke_workflow_is_the_only_place_that_opts_out():
    """The opt-out belongs to the boot-only gate, never to a release."""
    root = _BACKEND.parent
    smoke = (root / ".github/workflows/app-build-smoke.yml").read_text(encoding="utf-8")
    assert "ERUDI_ALLOW_MISSING_INFERENCE_BINARY" in smoke
    for path in _release_files():
        assert "ERUDI_ALLOW_MISSING_INFERENCE_BINARY" not in path.read_text(encoding="utf-8")


@pytest.mark.unit
def test_backend_spec_bundles_the_llama_artifacts_through_the_helper():
    # What ships is decided by pyi_llama_artifacts.collect_llama_artifacts (unit
    # tested on every OS): the spec passes it the build variant and appends its
    # output -- datas before Analysis, the runtime libraries verbatim after
    # it. No flavour path is hardcoded in the spec.
    spec = _read("backend.spec")
    assert "from pyi_llama_artifacts import (" in spec
    assert "    collect_llama_artifacts,\n" in spec
    assert "ERUDI_BUILD_VARIANT" in spec
    assert ".runtime_files" in spec
    assert '"llama-cpp" / "cuda" / "bin"' not in spec
    assert '"llama-cpp" / "cpu" / "bin"' not in spec
    # The runtime libraries are appended after Analysis, never ridden in datas.
    analysis = spec.index("a = Analysis(")
    append = spec.index('a.datas.append((_name, _src, "DATA"))')
    assert append > analysis


@pytest.mark.unit
def test_backend_spec_strips_then_guards_cublas():
    # The cuBLAS DLLs PyInstaller finds by scanning llama-server's imports are
    # dropped right after Analysis (before the verbatim cuda/bin copies are
    # appended to a.datas), and the guard runs last, over the final TOCs.
    spec = _read("backend.spec")
    analysis = spec.index("a = Analysis(")
    strip = spec.index("drop_toplevel_cublas(a.binaries)")
    append = spec.index('a.datas.append((_name, _src, "DATA"))')
    guard = spec.index("assert_cublas_only_in_cuda_bin(a.binaries, a.datas)")
    assert analysis < strip < append < guard


@pytest.mark.unit
def test_release_workflow_rejects_cublas_outside_cuda_bin():
    step = next(
        s for s in _release_steps() if s.get("name") == "Verify the bundled inference binary"
    )
    run = step["run"]
    assert "cublas*.dll" in run
    assert "artifacts/llama-cpp/cuda/bin" in run


# The release's build legs: each workflow's job checks out and runs the one
# composite action that holds every step of a leg (.github/actions/release-build).
_RELEASE_WORKFLOWS = ("release.yml", "release-cuda.yml")
_RELEASE_BUILD = ".github/actions/release-build/action.yml"


def _release_files():
    root = _BACKEND.parent
    return [root / ".github/workflows" / name for name in _RELEASE_WORKFLOWS] + [
        root / _RELEASE_BUILD
    ]


def _release_steps():
    import yaml  # langchain-core's dependency, in every lock (and meta/dev.txt)

    action = yaml.safe_load((_BACKEND.parent / _RELEASE_BUILD).read_text(encoding="utf-8"))
    return action["runs"]["steps"]


def _step(steps, name):
    (step,) = [s for s in steps if s.get("name") == name]
    return step


@pytest.mark.unit
def test_release_compiles_the_cpu_flavour_on_the_cuda_legs():
    """The CUDA installers ship the CPU llama-server for the processor engine.

    Its compile is a separate step gated on the CUDA legs, after the CUDA
    compile and before PyInstaller, one per OS.
    """
    steps = _release_steps()
    names = [s.get("name") for s in steps]
    win = _step(steps, "Build the CPU llama-server too (Windows CUDA leg)")
    linux = _step(steps, "Build the CPU llama-server too (Linux CUDA leg)")
    assert win["if"] == "inputs.llama_build == 'cuda' && runner.os == 'Windows'"
    assert win["run"].strip() == "./scripts/dev/backend/build-llamacpp-cpu-win.ps1"
    assert linux["if"] == "inputs.llama_build == 'cuda' && runner.os == 'Linux'"
    assert linux["run"].strip() == "bash scripts/dev/backend/build-llamacpp-cpu-linux.sh"
    bundle = names.index("Build backend bundle")
    for step, primary in (
        (win, "Build the CUDA llama-server (Windows CUDA leg)"),
        (linux, "Build the CUDA llama-server (Linux CUDA leg)"),
    ):
        assert names.index(primary) < names.index(step["name"]) < bundle


@pytest.mark.unit
def test_release_verifies_both_flavours_in_the_cuda_bundle():
    """The Verify step checks each flavour at its explicit path.

    A single `find -print -quit` would be satisfied by either copy; the CPU
    copy is started with --version on every leg (it needs no driver), and must
    not carry the CUDA runtime (a CPU binary that loads cudart is the CUDA
    build in the wrong folder).
    """
    run = _step(_release_steps(), "Verify the bundled inference binary")["run"]
    assert "-print -quit" not in run
    assert "llama-cpp/cpu/bin" in run
    assert "llama-cpp/cuda/bin" in run
    assert '"$cpu_exe" --version' in run
    assert "cudart64_12.dll" in run
    assert 'if [ -f "$cpu_dir/cudart64_12.dll" ]' in run


@pytest.mark.unit
def test_specs_collect_docx_as_pyz_and_source_files():
    # python-docx loads default-styles.xml (and the four other default parts)
    # through os.path.join(<docx/parts dir>, "..", "templates", ...). A `.docx`
    # saved without a styles part (TextEdit) reaches that path. In the frozen
    # app docx/parts/ is not a directory (its modules live in the PYZ), so the
    # OS cannot resolve the `..` on macOS or Linux (only Windows normalises it
    # lexically) and the read fails with ENOENT (#705).
    # "pyz+py" also writes the sources, which makes docx/parts/ exist on disk.
    # backend-cpu.spec executes backend.spec in its own namespace, so the three
    # specs carry the one option as long as the two Analysis calls do.
    option = 'module_collection_mode={"docx": "pyz+py"}'
    assert option in _read("backend.spec")
    assert option in _read("backend-mac-silicon.spec")
    assert "backend.spec" in _read("backend-cpu.spec")


@pytest.mark.unit
def test_every_spec_ships_the_frozen_e5_tokenizer():
    # KB chunking and retrieval count tokens with the e5 tokenizer frozen in
    # the repository; src/ingestion/chunking.py reads it at
    # ROOT_DIR/src/ingestion/e5_tokenizer.json.gz, so a bundle without it at
    # that path cannot ingest a document. backend-cpu.spec executes
    # backend.spec, so the two Analysis inputs cover the three specs.
    entry = (
        'datas.append((str(spec_root / "src" / "ingestion" / "e5_tokenizer.json.gz"),'
        ' "src/ingestion"))'
    )
    assert entry in _read("backend.spec")
    assert entry in _read("backend-mac-silicon.spec")
    assert "backend.spec" in _read("backend-cpu.spec")
    assert (_BACKEND / "src" / "ingestion" / "e5_tokenizer.json.gz").is_file()


@pytest.mark.unit
def test_every_spec_ships_the_built_in_skills():
    # src/skills/library.py reads them at ROOT_DIR/src/skills/bundled; the
    # loop keeps the tree, the licence files included.
    for spec in ("backend.spec", "backend-mac-silicon.spec"):
        text = _read(spec)
        start = text.index('_bundled_skills = spec_root / "src" / "skills" / "bundled"')
        datas: list = []
        names = {"spec_root": _BACKEND, "datas": datas}
        exec(text[start : text.index("\n\n", start)], names)  # noqa: S102 -- the spec's own lines
        shipped = {pathlib.Path(source).name: target for source, target in datas}
        root = pathlib.Path("src/skills/bundled/skill-creator")
        assert pathlib.Path(shipped["SKILL.md"]) == root
        assert pathlib.Path(shipped["scripts.md"]) == root / "references"
        assert {"LICENSE.txt", "NOTICE.txt"} <= set(shipped)
    assert "backend.spec" in _read("backend-cpu.spec")


@pytest.mark.unit
def test_release_and_smoke_check_the_frozen_bundle_ships_the_docx_parts():
    # The spec option is only text; what proves it is the frozen tree on disk.
    # Both the release build and the boot gate run the check right after
    # PyInstaller, on every leg (it only walks the directory).
    import yaml

    root = _BACKEND.parent
    smoke = yaml.safe_load(
        (root / ".github/workflows/app-build-smoke.yml").read_text(encoding="utf-8")
    )
    for workflow, steps in (
        (_RELEASE_BUILD, _release_steps()),
        ("app-build-smoke.yml", next(iter(smoke["jobs"].values()))["steps"]),
    ):
        names = [s.get("name") for s in steps]
        step = _step(steps, "Check the frozen backend ships python-docx's default parts")
        assert "scripts/ci/check_docx_default_parts.py backend/dist" in step["run"], workflow
        assert "if" not in step, workflow
        freeze = next(
            i for i, s in enumerate(steps) if "pyinstaller backend/" in str(s.get("run", ""))
        )
        assert freeze < names.index(step["name"]), workflow


@pytest.mark.unit
def test_mac_app_signature_is_verified_in_smoke_and_before_the_release_publishes():
    # Without a certificate electron-builder signs the main executable only, which
    # `codesign --verify --deep --strict` rejects and macOS 26 refuses to launch
    # (#690). The smoke leg (a dispatch, never a pull request) has it sign every
    # file ad hoc (`-c.mac.identity=-`) and verifies; the release builds with no
    # publish, verifies the signed and notarized app, and only then publishes it.
    import yaml

    root = _BACKEND.parent
    script = "scripts/ci/check_mac_app_signature.sh"
    smoke = yaml.safe_load(
        (root / ".github/workflows/app-build-smoke.yml").read_text(encoding="utf-8")
    )
    (job,) = [
        job
        for job in smoke["jobs"].values()
        if any(leg["dist_script"] == "dist:mac" for leg in job["strategy"]["matrix"]["include"])
    ]
    mac = next(
        leg for leg in job["strategy"]["matrix"]["include"] if leg["dist_script"] == "dist:mac"
    )
    assert mac["eb_sign_args"] == "-c.mac.identity=-"
    steps = job["steps"]
    names = [s.get("name") for s in steps]
    build = _step(steps, "Build packaged app (unsigned, no publish)")
    assert "matrix.eb_sign_args" in build["run"]
    check = _step(steps, "Check the macOS app signature")
    assert check["if"] == "runner.os == 'macOS'"
    assert check["run"].strip() == f"bash {script} frontend/dist/mac-arm64/Erudi.app"
    assert names.index(build["name"]) < names.index(check["name"])

    steps = _release_steps()
    names = [s.get("name") for s in steps]
    generic = _step(steps, "Build, sign and publish (electron-builder)")
    assert generic["if"] == "inputs.variant != 'mac-arm'"
    build = _step(steps, "Build and sign (electron-builder, macOS)")
    assert "--publish never" in build["run"]
    assert "--publish always" not in build["run"]
    verify = _step(steps, "Verify the macOS app signature")
    assert verify["run"].strip() == f"bash {script} --release frontend/dist/mac-arm64/Erudi.app"
    publish = _step(steps, "Publish the macOS artifacts (electron-builder)")
    assert "--prepackaged dist/mac-arm64/Erudi.app" in publish["run"]
    assert "--publish always" in publish["run"]
    for step in (build, verify, publish):
        assert step["if"] == "inputs.variant == 'mac-arm'"
    assert names.index(build["name"]) < names.index(verify["name"]) < names.index(publish["name"])


@pytest.mark.unit
def test_mac_signature_script_only_verifies_and_the_local_build_signs_ad_hoc():
    root = _BACKEND.parent
    text = (root / "scripts/ci/check_mac_app_signature.sh").read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "codesign --verify --deep --strict" in code
    assert "codesign --force" not in code
    assert "--sign" not in code
    assert "Authority=Developer ID Application:" in code
    assert "TeamIdentifier=$RELEASE_TEAM_ID" in code
    assert 'RELEASE_TEAM_ID="FAF8JCAT86"' in code
    assert "xcrun stapler validate" in code
    assert "runtime" in code

    build = (root / "scripts/build/build-mac-silicon.sh").read_text(encoding="utf-8")
    assert '"-c.mac.identity=-"' in build
    assert 'npm run dist:mac -- ${EB_SIGN_ARGS[@]+"${EB_SIGN_ARGS[@]}"}' in build
    assert "codesign --force" not in build
    assert "--prepackaged" not in build
    assert "dist/mac-arm64/Erudi.app" in build
    assert build.index("npm run dist:mac") < build.index("check_mac_app_signature.sh")


# ── The compiled smoke-build flag (#739, plan §3.2) ───────────────────────────
#
# The three specs compile `_erudi_build_flags.py` into the PYZ through
# pyi_build_flags.prepare_build_flags (tests/test_pyi_build_flags.py). A spec
# only runs under PyInstaller, so these tests execute each one with
# PyInstaller's spec globals stubbed. The stubbed Analysis records what it
# receives and resolves the flags module the way PyInstaller does: the first
# `pathex` directory that holds it wins.

_SEAM_VARIABLES = (
    # The backend's seam variables (plan §3.2.3); the canary sets every one.
    "ERUDI_MOCK_INFERENCE_ARGV",
    "ERUDI_MOCK_MLX_SERVER",
    "ERUDI_MOCK_MLX_EMBEDDER",
    "ERUDI_MOCK_EMBEDDER_ARGV",
    "ERUDI_MOCK_CATALOG_URL",
    "ERUDI_MOCK_KEYRING",
)

_FLAGS_FILE = "_erudi_build_flags.py"


class _Recorded:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.binaries = []
        self.datas = []
        self.pure = []
        self.scripts = []


def _resolve_by_pathex(pathex):
    for directory in pathex:
        candidate = pathlib.Path(directory) / _FLAGS_FILE
        if candidate.is_file():
            return candidate
    return None


def _exec_spec(name, tmp_path, monkeypatch, *, smoke, resolve=_resolve_by_pathex, root=_BACKEND):
    """Execute a spec as PyInstaller would, and return its stubbed Analysis."""
    import sys
    import types

    hooks = types.ModuleType("PyInstaller.utils.hooks")
    hooks.collect_all = lambda *a, **k: ([], [], [])
    hooks.collect_data_files = lambda *a, **k: []
    hooks.collect_submodules = lambda *a, **k: []
    hooks.copy_metadata = lambda *a, **k: []
    for module_name, module in (
        ("PyInstaller", types.ModuleType("PyInstaller")),
        ("PyInstaller.utils", types.ModuleType("PyInstaller.utils")),
        ("PyInstaller.utils.hooks", hooks),
    ):
        monkeypatch.setitem(sys.modules, module_name, module)
    # backend-cpu.spec writes ERUDI_BUILD_VARIANT; setenv restores it afterwards.
    monkeypatch.setenv("ERUDI_BUILD_VARIANT", "cuda")
    monkeypatch.setenv("ERUDI_ALLOW_MISSING_INFERENCE_BINARY", "1")
    if smoke:
        monkeypatch.setenv("ERUDI_SMOKE_BUILD", "1")
    else:
        monkeypatch.delenv("ERUDI_SMOKE_BUILD", raising=False)
    analyses = []

    def analysis(*args, **kwargs):
        recorded = _Recorded(*args, **kwargs)
        found = resolve(kwargs["pathex"])
        if found is not None and "_erudi_build_flags" in kwargs["hiddenimports"]:
            recorded.pure = [("_erudi_build_flags", str(found), "PYMODULE")]
        analyses.append(recorded)
        return recorded

    path = root / name
    namespace = {
        "SPECPATH": str(root),
        "SPEC": str(path),
        "specnm": path.stem,
        "workpath": str(tmp_path / "work"),
        "DISTPATH": str(tmp_path / "dist"),
        "Analysis": analysis,
        "PYZ": _Recorded,
        "EXE": _Recorded,
        "COLLECT": _Recorded,
    }
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    (built,) = analyses
    return built


def _flags_value(analysis):
    """SMOKE_BUILD of the flags module the Analysis collected."""
    ((_, source, _),) = [e for e in analysis.pure if e[0] == "_erudi_build_flags"]
    namespace: dict = {}
    exec(compile(pathlib.Path(source).read_text(encoding="utf-8"), source, "exec"), namespace)
    return namespace["SMOKE_BUILD"]


_SPECS = ("backend.spec", "backend-cpu.spec", "backend-mac-silicon.spec")
# The specs that call Analysis themselves: backend-cpu.spec runs backend.spec's
# code (pathex, the post-Analysis check), so its own rows are the two above.
_ANALYSIS_SPECS = ("backend.spec", "backend-mac-silicon.spec")


@pytest.mark.unit
@pytest.mark.parametrize("name", _SPECS)
def test_every_spec_ships_the_catalog_with_its_version(name, tmp_path, monkeypatch):
    # The version says which of the bundled and the saved catalog is newer
    # (src/database/catalog_store.py, #403): a bundle without it runs on an
    # older saved catalog after an update. `pull_catalog.py` writes the file,
    # so the spec runs on a copy of the tree that holds one.
    root = tmp_path / "backend"
    skipped = ("tests", "data", "logs", "venv", ".venv", "forks", "artifacts", "dist", "build")
    shutil.copytree(_BACKEND, root, ignore=shutil.ignore_patterns(*skipped, "__pycache__"))
    database = root / "src" / "database"
    (database / "catalog_snapshot_version.json").write_text('{"sequence": 1}', encoding="utf-8")
    datas = dict(_exec_spec(name, tmp_path, monkeypatch, smoke=False, root=root).kwargs["datas"])
    fmt = "mlx" if "mac" in name else "gguf"
    for shipped in (f"catalog_snapshot_{fmt}.json", "catalog_snapshot_version.json"):
        assert datas[str(database / shipped)] == "src/database"


@pytest.fixture
def decoy_flags_module():
    """A stray `_erudi_build_flags.py` saying True, in the spec's own directory."""
    decoy = _BACKEND / _FLAGS_FILE
    if decoy.exists():
        pytest.fail(f"{decoy} exists before the test: no build may carry it, remove it")
    decoy.write_text("SMOKE_BUILD = True\n", encoding="utf-8")
    try:
        yield decoy
    finally:
        decoy.unlink()


@pytest.mark.unit
@pytest.mark.parametrize("name", _SPECS)
def test_a_release_build_compiles_the_false_flag_and_leaves_the_seams_out(
    name, tmp_path, monkeypatch
):
    from src.core.build_flags import SEAM_PACKAGES

    analysis = _exec_spec(name, tmp_path, monkeypatch, smoke=False)
    assert _flags_value(analysis) is False
    assert "_erudi_build_flags" in analysis.kwargs["hiddenimports"]
    for package in SEAM_PACKAGES:
        assert package in analysis.kwargs["excludes"], package
        hidden = analysis.kwargs["hiddenimports"]
        assert not [n for n in hidden if n == package or n.startswith(package + ".")]
    # The flags module is generated in the build's work directory, never in
    # the source tree that dev runs import from.
    assert not (_BACKEND / _FLAGS_FILE).exists()


@pytest.mark.unit
@pytest.mark.parametrize("name", _SPECS)
def test_a_smoke_build_compiles_the_true_flag_and_keeps_the_seams(name, tmp_path, monkeypatch):
    from src.core.build_flags import SEAM_PACKAGES

    analysis = _exec_spec(name, tmp_path, monkeypatch, smoke=True)
    assert _flags_value(analysis) is True
    assert "_erudi_build_flags" in analysis.kwargs["hiddenimports"]
    for package in SEAM_PACKAGES:
        assert package not in analysis.kwargs["excludes"], package
    # The seam modules and what they import (modulefinder), so the smoke
    # build carries them whatever imports them lazily.
    for module in ("src.seams", "src.seams.llama", "src.seams.mlx", "runpy"):
        assert module in analysis.kwargs["hiddenimports"], module


@pytest.mark.unit
@pytest.mark.parametrize("name", _ANALYSIS_SPECS)
def test_a_stray_flags_module_beside_the_spec_does_not_win(
    name, tmp_path, monkeypatch, decoy_flags_module
):
    # The work directory comes first in pathex, so a stray file in backend/
    # cannot turn a release into a smoke build.
    analysis = _exec_spec(name, tmp_path, monkeypatch, smoke=False)
    assert pathlib.Path(analysis.kwargs["pathex"][0]) == tmp_path / "work" / "erudi_build_flags"
    assert _flags_value(analysis) is False


@pytest.mark.unit
@pytest.mark.parametrize("name", _ANALYSIS_SPECS)
def test_the_build_fails_when_the_analysis_collects_another_flags_module(
    name, tmp_path, monkeypatch, decoy_flags_module
):
    # Whatever puts it first (a hook, a path added later), a flags module
    # collected from anywhere but the generated file fails the build.
    with pytest.raises(SystemExit, match="_erudi_build_flags"):
        _exec_spec(
            name, tmp_path, monkeypatch, smoke=False, resolve=lambda pathex: decoy_flags_module
        )


@pytest.mark.unit
@pytest.mark.parametrize("name", _ANALYSIS_SPECS)
def test_the_build_fails_when_the_analysis_misses_the_flags_module(name, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="_erudi_build_flags"):
        _exec_spec(name, tmp_path, monkeypatch, smoke=False, resolve=lambda pathex: None)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["backend.spec", "backend-mac-silicon.spec"])
def test_the_specs_ship_the_build_flags_accessor(name):
    # run.py imports it in a function (the --build-flags mode); pinned like
    # the other modules of ours that static analysis could miss.
    assert '"src.core.build_flags",' in _read(name)


def _workflow(name):
    import yaml

    root = _BACKEND.parent
    return yaml.safe_load((root / ".github/workflows" / name).read_text(encoding="utf-8"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("script", "freeze"),
    [
        ("build-mac-silicon.sh", "-m PyInstaller backend-mac-silicon.spec"),
        ("build-win-cuda.ps1", "-m PyInstaller backend.spec"),
    ],
)
def test_the_local_build_scripts_check_they_froze_a_release_build(script, freeze):
    text = (_BACKEND.parent / "scripts" / "build" / script).read_text(encoding="utf-8")
    # A local build is a release build: the script refuses to package anything
    # else, right after the freeze.
    lines = text.splitlines()
    freeze_at = next(i for i, line in enumerate(lines) if freeze in line)
    check_at = next(
        i
        for i, line in enumerate(lines)
        if "check_build_flags.py" in line and "--expect-smoke false" in line
    )
    assert freeze_at < check_at


@pytest.mark.unit
def test_release_freezes_with_the_smoke_build_variable_pinned_off():
    # Pinned to "0" on the freeze step, so nothing in the runner's environment
    # can turn a release into a smoke build, and named nowhere else.
    (*workflows, action) = _release_files()
    assert action.read_text(encoding="utf-8").count("ERUDI_SMOKE_BUILD") == 1
    for workflow in workflows:
        assert "ERUDI_SMOKE_BUILD" not in workflow.read_text(encoding="utf-8"), workflow.name
    freeze = _step(_release_steps(), "Build backend bundle")
    assert freeze["env"]["ERUDI_SMOKE_BUILD"] == "0"


@pytest.mark.unit
def test_the_smoke_gate_freezes_a_smoke_build():
    job = next(iter(_workflow("app-build-smoke.yml")["jobs"].values()))
    (freeze,) = [s for s in job["steps"] if "pyinstaller backend/" in str(s.get("run", ""))]
    assert freeze["env"]["ERUDI_SMOKE_BUILD"] == "1"
    assert "ERUDI_SMOKE_BUILD" not in (job.get("env") or {})


@pytest.mark.unit
def test_the_smoke_gate_checks_it_froze_a_smoke_build():
    job = next(iter(_workflow("app-build-smoke.yml")["jobs"].values()))
    steps = job["steps"]
    names = [s.get("name") for s in steps]
    check = _step(steps, "Check the frozen backend is a smoke build")
    assert "scripts/ci/check_build_flags.py" in check["run"]
    assert "--expect-smoke true" in check["run"]
    assert "if" not in check
    freeze = next(i for i, s in enumerate(steps) if "pyinstaller backend/" in str(s.get("run", "")))
    assert freeze < names.index(check["name"])


_SMOKE_MARKER = "erudiSmokeBuild"


@pytest.mark.unit
def test_only_the_smoke_gate_marks_the_packaged_app_as_a_smoke_build():
    # The marker electron-builder writes into the packaged package.json
    # (-c.extraMetadata), the only thing that lets Electron honour
    # ERUDI_DISABLE_AUTOUPDATE (frontend/src/utils/smokeBuild.js). A release,
    # a local build and the shared builder config never carry it.
    root = _BACKEND.parent
    source = (root / "frontend/src/utils/smokeBuild.js").read_text(encoding="utf-8")
    assert f'SMOKE_BUILD_KEY = "{_SMOKE_MARKER}"' in source
    smoke = (root / ".github/workflows/app-build-smoke.yml").read_text(encoding="utf-8")
    assert smoke.count(f"-c.extraMetadata.{_SMOKE_MARKER}=true") == 1
    # An allowlist: every workflow, every script, the builder config and the
    # package manifest are scanned, and only these may name the marker or the
    # variable. The end-to-end launcher sets the variable for the app it
    # starts; only the smoke gate, the release's macOS test build
    # (e2e-mac.yml, held below to its one job) and the same build on a
    # developer's Mac (mac_e2e.py, held below) package an app that honours it.
    allowed = {
        ".github/workflows/app-build-smoke.yml": {_SMOKE_MARKER, "ERUDI_DISABLE_AUTOUPDATE"},
        ".github/workflows/e2e-mac.yml": {_SMOKE_MARKER},
        "scripts/dev/mac_e2e.py": {_SMOKE_MARKER},
        "scripts/ci/launch_packaged_app.py": {"ERUDI_DISABLE_AUTOUPDATE"},
    }
    scanned = [
        *sorted((root / ".github/workflows").iterdir()),
        *sorted(p for p in (root / ".github/actions").rglob("*") if p.is_file()),
        *sorted(
            p for p in (root / "scripts").rglob("*") if p.is_file() and "__pycache__" not in p.parts
        ),
        root / "frontend/electron-builder.yml",
        root / "frontend/package.json",
    ]
    assert root / ".github/workflows/release.yml" in scanned
    assert root / _RELEASE_BUILD in scanned
    for path in scanned:
        relative = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for name in (_SMOKE_MARKER, "ERUDI_DISABLE_AUTOUPDATE"):
            if name in text:
                assert name in allowed.get(relative, set()), (relative, name)


def _mentions(step, needle):
    env = step.get("env") or {}
    return any(needle in key for key in env) or needle in str(step.get("run", ""))


@pytest.mark.unit
def test_only_the_canary_sets_seam_variables_in_release():
    # The release workflows set none (their jobs only check out and run the
    # build action); in the action, the canary is the only step that does.
    for name in _RELEASE_WORKFLOWS:
        text = (_BACKEND.parent / ".github/workflows" / name).read_text(encoding="utf-8")
        for variable in (*_SEAM_VARIABLES, "ERUDI_MOCK_"):
            assert variable not in text, (name, variable)
    for step in _release_steps():
        if step.get("name") == "Canary boot with the seam variables set":
            continue
        for variable in (*_SEAM_VARIABLES, "ERUDI_MOCK_"):
            assert not _mentions(step, variable), step.get("name")


@pytest.mark.unit
def test_release_checks_the_frozen_backend_is_a_release_build_before_publishing():
    steps = _release_steps()
    names = [s.get("name") for s in steps]
    check = _step(steps, "Check the frozen backend is a release build")
    canary = _step(steps, "Canary boot with the seam variables set")
    for step in (check, canary):
        # Every leg: the five installers.
        assert "if" not in step, step["name"]
    assert "scripts/ci/check_build_flags.py" in check["run"]
    assert "--expect-smoke false" in check["run"]

    env = canary["env"]
    for variable in _SEAM_VARIABLES:
        assert env.get(variable), variable
    assert "runner.temp" in env["ERUDI_DATA_ROOT"]
    assert str(env["ERUDI_FORCE_CPU"]) == "1"
    run = canary["run"]
    assert "scripts/ci/smoke_boot.py" in run
    assert '--log-file "$ERUDI_DATA_ROOT/logs/backend.log"' in run
    # The texts the lifespan check writes (src/core/build_flags.py): no seam
    # armed or refusing (the lock would be open), and the closed lock's line
    # present, so a backend that stopped checking cannot pass by silence.
    from src.core.build_flags import (
        SEAM_ACTIVE_WARNING,
        SEAM_INACTIVE_INFO,
        SEAM_REFUSED_WARNING,
    )

    assert f'--forbid-in-log "{SEAM_ACTIVE_WARNING}"' in run
    assert f'--forbid-in-log "{SEAM_REFUSED_WARNING}"' in run
    assert f'--require-in-log "{SEAM_INACTIVE_INFO}"' in run
    # The boot writes nothing into the tree electron-builder packages next.
    stamp = run.index('touch "$stamp"')
    boot = run.index("scripts/ci/smoke_boot.py")
    guard = run.index('find backend/dist -newer "$stamp"')
    assert stamp < boot < guard

    freeze = names.index("Build backend bundle")
    publish = min(
        names.index("Build, sign and publish (electron-builder)"),
        names.index("Build and sign (electron-builder, macOS)"),
    )
    assert freeze < names.index(check["name"]) < names.index(canary["name"]) < publish


# ── The release's macOS test build (e2e-mac.yml) ─────────────────────────────


def _e2e_mac_steps():
    workflow = _workflow("e2e-mac.yml")
    return workflow, workflow["jobs"]["e2e-mac"]["steps"]


@pytest.mark.unit
def test_the_mac_test_build_is_a_smoke_build_and_named_in_its_one_job_only():
    # The release's macOS end-to-end job rebuilds the app as a test build
    # (the signed installer has no seam): the flag and the marker live in its
    # freeze and packaging steps, nowhere else of the workflow, and never in
    # a release file.
    workflow, steps = _e2e_mac_steps()
    text = (_BACKEND.parent / ".github/workflows/e2e-mac.yml").read_text(encoding="utf-8")
    assert text.count("ERUDI_SMOKE_BUILD") == 1 and text.count(_SMOKE_MARKER) == 1
    freeze = _step(steps, "Freeze the backend as a test build")
    assert freeze["env"] == {"ERUDI_SMOKE_BUILD": "1"}
    assert "pyinstaller backend/backend-mac-silicon.spec" in freeze["run"]
    check = _step(steps, "Check the frozen backend is a test build")
    assert "scripts/ci/check_build_flags.py" in check["run"]
    assert "--expect-smoke true" in check["run"]
    package = _step(steps, "Package the test app (unsigned, never published)")
    assert f"-c.extraMetadata.{_SMOKE_MARKER}=true" in package["run"]
    names = [st.get("name") for st in steps]
    assert names.index(freeze["name"]) < names.index(check["name"]) < names.index(package["name"])
    for path in _release_files():
        assert "e2e-mac" not in path.read_text(encoding="utf-8"), path.name


@pytest.mark.unit
def test_the_mac_test_build_can_never_reach_a_release():
    # Read-only token everywhere, no secret, an unpacked app (no DMG, no zip)
    # that is never published nor uploaded: the only artifacts are the
    # status and the failure logs, under names of their own that no
    # publication or annotation pattern of the N1 stages matches.
    workflow, steps = _e2e_mac_steps()
    assert workflow["permissions"] == {}
    for name, job in workflow["jobs"].items():
        assert job["permissions"] == {"contents": "read"}, name
    text = (_BACKEND.parent / ".github/workflows/e2e-mac.yml").read_text(encoding="utf-8")
    assert "secrets." not in text and "CSC_LINK" not in text and "APPLE_" not in text
    package = _step(steps, "Package the test app (unsigned, never published)")
    assert "--mac dir" in package["run"] and "--publish never" in package["run"]
    assert "-c.mac.identity=-" in package["run"]
    assert "publish always" not in text and "release:mac" not in text
    uploads = [st for st in steps if str(st.get("uses", "")).startswith("actions/upload-artifact@")]
    assert {u["with"]["name"] for u in uploads} == {"e2e-mac-status", "e2e-mac-failure"}
    for upload in uploads:
        for path in str(upload["with"]["path"]).split():
            assert "dist" not in path and not path.endswith((".app", ".dmg", ".zip")), path


@pytest.mark.unit
def test_the_local_mac_test_build_can_never_reach_a_release():
    # The same test build on a developer's Mac: unpacked, signed ad hoc, never
    # published nor notarized, and run by no workflow nor action.
    root = _BACKEND.parent
    script = (root / "scripts/dev/mac_e2e.py").read_text(encoding="utf-8")
    assert script.count('["npx", "--no-install", "electron-builder", *PACKAGE_ARGS]') == 1
    assert script.count("npx") == 2  # that call, and the tool preflight looks for
    packaging = script.split("PACKAGE_ARGS = (")[1].split(")  # fmt: skip")[0]
    args = [a.strip().strip("f").strip('"') for a in packaging.split(",") if a.strip()]
    assert args[:2] == ["--mac", "dir"]
    assert args[args.index("--publish") + 1] == "never"
    assert {"-c.mac.identity=-", "-c.mac.notarize=false"} <= set(args)
    assert "publish always" not in script and "release:mac" not in script
    ci = [
        *(root / ".github/workflows").iterdir(),
        *(p for p in (root / ".github/actions").rglob("*") if p.is_file()),
    ]
    for path in ci:
        text = path.read_text(encoding="utf-8")
        assert "mac_e2e.sh" not in text and "mac_e2e.py" not in text, path.name


_PROBE_STEP = "Probe the shell tool in the frozen backend"


@pytest.mark.unit
def test_release_and_smoke_probe_the_shell_tool_in_the_frozen_backend():
    jobs = _workflow("app-build-smoke.yml")["jobs"]
    for where, steps in (
        (_RELEASE_BUILD, _release_steps()),
        *((name, job["steps"]) for name, job in jobs.items()),
    ):
        names = [s.get("name") for s in steps]
        probe = _step(steps, _PROBE_STEP)
        # Every leg, and a failing probe fails the leg.
        assert "if" not in probe and "continue-on-error" not in probe, where
        assert '"$exe" --bashkit-probe' in probe["run"], where
        assert probe["env"] == {"ERUDI_PROBE_TRASH": "1"}, where
        freeze = next(
            i for i, s in enumerate(steps) if "pyinstaller backend/" in str(s.get("run", ""))
        )
        assert freeze < names.index(_PROBE_STEP), where


@pytest.mark.unit
@pytest.mark.parametrize("name", ["backend.spec", "backend-mac-silicon.spec"])
def test_specs_collect_the_shell_tool_dependencies(name):
    spec = _read(name)
    assert '"src.core.bashkit_probe",' in spec
    assert '"bashkit._bashkit",' in spec
    assert '"send2trash.mac.legacy"' in spec
    assert '_bashkit_optional = ("bashkit.deepagents", "bashkit.pydantic_ai")' in spec
    assert "*_bashkit_optional," in spec


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "platform", "modules"),
    [
        ("backend-mac-silicon.spec", "darwin", {"keyring.backends.macOS"}),
        (
            "backend.spec",
            "win32",
            {
                "keyring.backends.Windows",
                "win32ctypes.pywin32.pywintypes",
                "win32ctypes.pywin32.win32cred",
            },
        ),
        (
            "backend-cpu.spec",
            "linux",
            {"keyring.backends.SecretService", "secretstorage", "jeepney"},
        ),
    ],
)
def test_specs_collect_the_credential_store_of_their_system(
    name, platform, modules, tmp_path, monkeypatch
):
    monkeypatch.setattr("sys.platform", platform)
    analysis = _exec_spec(name, tmp_path, monkeypatch, smoke=False)
    collected = {m for m in analysis.kwargs["hiddenimports"] if "keyring" in m or m in modules}
    assert collected == modules
