"""Every Hugging Face request the backend makes goes to ``HF_ENDPOINT``.

The end-to-end suite provisions its models through the app's real download
path, against the Hugging Face mock (``tools/inference-mock/hf_mock_server.py``)
the launcher points ``HF_ENDPOINT`` at. That holds only if no Hub entry point
of the backend ignores the variable, so this test runs each of them in a fresh
interpreter started with ``HF_ENDPOINT`` set (``huggingface_hub`` reads it at
import, in ``constants.ENDPOINT``, which ``HfApi`` and ``HfFileSystem``
default to), with every name resolution other than the loopback refused and
recorded:

* the Explore search (``list_models``, then one ``model_info`` per hit for its
  size);
* the model download (``repo_info(files_metadata=True)``,
  ``list_repo_files``, ``HfFileSystem.get_file`` by ranges), the capabilities
  read from the downloaded files, the sampling hints read after it;
* a download that meets a 429 and recovers, and a download cancelled while its
  transfer is held;
* the e5 snapshot of the macOS embedding gate (``snapshot_download`` of the
  seven files ``REQUIRED_FILES`` lists).

The mock's journal then says what reached it: every request answered, no
route it does not know.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tests._inference_mock import HF_MOCK_SERVER, load

pytestmark = pytest.mark.integration

BACKEND = Path(__file__).resolve().parents[1]

PROBE = r"""
import asyncio, json, os, socket, sys, threading, time
from pathlib import Path

outbound = []
_resolve = socket.getaddrinfo


def _guard(host, *args, **kwargs):
    if host not in ("127.0.0.1", "localhost", "::1"):
        outbound.append(str(host))
        raise OSError(f"outbound name resolution refused: {host}")
    return _resolve(host, *args, **kwargs)


socket.getaddrinfo = _guard
sys.path.insert(0, os.getcwd())

from src.core import config
from src.engines.cpu_engine import CPU_Engine

config.LLM_Engine = CPU_Engine
import huggingface_hub.constants
from src.domains.llms import endpoints, hf_search, services
from src.domains.llms.repository import (
    detect_supports_tools,
    detect_supports_vision,
    detect_wire_tools,
)
from src.ingestion import embedding_model

repos = json.loads(os.environ["PROBE_REPOS"])
control = Path(os.environ["ERUDI_MOCK_CONTROL_DIR"])
work = Path(os.environ["PROBE_WORK"])
result = {"endpoint": huggingface_hub.constants.ENDPOINT}


def download(link, name, tracker=None):
    final = work / name
    asyncio.run(
        services.download_llm(
            model_link=link,
            model_id=1,
            temp_save_dir=str(work / f"temp_{name}"),
            final_save_dir=str(final),
            tracker=tracker,
        )
    )
    return {
        "files": sorted(p.name for p in final.iterdir()),
        "supports_tools": detect_supports_tools(str(final)),
        "supports_tools_wire": detect_wire_tools(str(final)),
        "supports_vision": detect_supports_vision(str(final)),
    }


hits = hf_search.search_huggingface("erudi fixture")
result["search"] = {h["link"]: h["artifact_size_bytes"] for h in hits}
result["reference"] = download(repos["reference"], "reference")
result["vision"] = download(repos["vision"], "vision")
result["rate_limited"] = download(repos["rate_limited"], "rate_limited")
result["hints"] = endpoints._capture_hints_for_download(repos["reference"], work / "reference")

# A cancel while the transfer is held mid-file (the second range of the
# padded fixture): the tracker has counted the first blocks, not all of them.
tracker = services.DownloadTracker()
outcome = {}


def run_slow():
    try:
        download(repos["slow"], "slow", tracker)
        outcome["raised"] = None
    except Exception as exc:
        outcome["raised"] = type(exc).__name__


thread = threading.Thread(target=run_slow)
thread.start()
held = control / f"held-{os.environ['PROBE_HOLD_TOKEN']}"
deadline = time.monotonic() + 60
while not held.exists() and time.monotonic() < deadline:
    time.sleep(0.05)
outcome["held"] = held.exists()
outcome["percent_at_hold"] = tracker.percent
tracker.cancel()
(control / f"release-{os.environ['PROBE_HOLD_TOKEN']}").write_text("go")
thread.join(timeout=60)
# What the stopped transfer left on disk: download_llm promotes nothing
# (the cancel endpoint deletes the rest, end-to-end).
outcome["left_over"] = {
    p.relative_to(work).as_posix(): p.stat().st_size for p in work.glob("*slow*/**/*") if p.is_file()
}
result["cancel"] = outcome

embedding_model._fetch()
result["e5_available"] = embedding_model.embedding_model_available()
result["outbound"] = outbound
print("PROBE-RESULT " + json.dumps(result))
"""


@pytest.fixture(scope="module")
def hf():
    return load(HF_MOCK_SERVER)


@pytest.fixture(scope="module")
def probe(hf, tmp_path_factory):
    """Start the mock, run the probe against it, return (result, journal)."""
    root = tmp_path_factory.mktemp("hf-endpoint")
    control = root / "control"
    control.mkdir()
    config = hf.Config(fixtures_dir=root / "fixtures", control_dir=control)
    server = hf.make_server(config)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.daemon = True
    thread.start()
    script = root / "probe.py"
    script.write_text(PROBE, encoding="utf-8")
    work = root / "work"
    work.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HF_", "HUGGING")) and key != "ERUDI_DATA_ROOT"
    }
    env.update(
        HF_ENDPOINT=server.base_url,
        HF_HUB_DISABLE_XET="1",
        HF_HOME=str(root / "hf-home"),
        ERUDI_DATA_ROOT=str(root / "data"),
        ERUDI_MOCK_CONTROL_DIR=str(control),
        PROBE_WORK=str(work),
        PROBE_HOLD_TOKEN=hf.SLOW_HOLD_TOKEN,
        PROBE_REPOS=json.dumps(
            {
                "reference": hf.REFERENCE_REPO,
                "vision": hf.VISION_REPO,
                "rate_limited": hf.RATE_LIMITED_REPO,
                "slow": hf.SLOW_REPO,
            }
        ),
    )
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=BACKEND,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
    finally:
        server.shutdown()
        server.server_close()
    lines = [line for line in proc.stdout.splitlines() if line.startswith("PROBE-RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-5000:]
    journal = []
    for path in control.glob("journal-hf-*.ndjson"):
        journal += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(lines[0][len("PROBE-RESULT ") :]), journal, server


def test_huggingface_hub_reads_the_endpoint_from_the_environment(probe):
    result, _, server = probe
    assert result["endpoint"] == server.base_url


def test_no_name_outside_the_loopback_was_resolved(probe):
    result, _, _ = probe
    assert result["outbound"] == []


def test_the_search_finds_the_fixtures_and_measures_their_size(probe, hf):
    result, _, server = probe
    search = result["search"]
    assert hf.REFERENCE_REPO in search and hf.VISION_REPO in search
    # The size of what the download selects: the weights and the small files
    # beside them (the card, .gitattributes).
    files = server.repos[hf.REFERENCE_REPO].files.values()
    assert search[hf.REFERENCE_REPO] == sum(f.size for f in files)


def test_the_downloaded_models_have_the_fixtures_capabilities(probe):
    result, _, _ = probe
    assert "erudi-fixture-template-f16.gguf" in result["reference"]["files"]
    assert result["reference"]["supports_tools"] is True
    assert result["reference"]["supports_tools_wire"] is True
    assert result["reference"]["supports_vision"] is False
    assert result["vision"]["supports_vision"] is True
    assert "mmproj-erudi-fixture-vision-f16.gguf" in result["vision"]["files"]


def test_a_429_is_retried_and_the_download_completes(probe, hf):
    result, journal, _ = probe
    assert result["rate_limited"]["files"]
    statuses = [
        r["status"]
        for r in journal
        if r["event"] == "request"
        and r["method"] == "GET"
        and r["path"].startswith(f"/{hf.RATE_LIMITED_REPO}/resolve/")
        and r["path"].endswith(".gguf")
    ]
    assert statuses[0] == 429 and 302 in statuses[1:]


def test_a_cancel_while_the_transfer_is_held_promotes_nothing(probe, hf):
    result, _, _ = probe
    cancel = result["cancel"]
    assert cancel["held"] is True
    assert 0 < cancel["percent_at_hold"] < 100
    assert cancel["raised"] == "DownloadCancelled"
    # The held range is the file's last: the transfer sees the cancel once it
    # has written it, so the temporary folder holds the weights, and nothing
    # reaches the final folder. Deleting the temporary folder is the cancel
    # endpoint's (download.spec.js checks it end to end).
    assert cancel["left_over"] == {"temp_slow/erudi-fixture-slow-f16.gguf": hf.SLOW_SIZE}
    assert not any(path.startswith("slow/") for path in cancel["left_over"])


def test_the_sampling_hints_are_read_from_the_mock(probe, hf):
    # A GGUF folder carries no generation_config.json: the hints come from the
    # Hub, the repository's GGUF metadata (its trained window) and its files.
    result, journal, _ = probe
    assert result["hints"]["context_length"] == 4096
    asked = [
        (r["method"], r["path"], r.get("query", ""))
        for r in journal
        if r["event"] == "request" and hf.REFERENCE_REPO in r["path"]
    ]
    assert ("GET", f"/api/models/{hf.REFERENCE_REPO}", "expand=gguf") in asked
    assert ("HEAD", f"/{hf.REFERENCE_REPO}/resolve/main/generation_config.json", "") in asked


def test_the_e5_snapshot_is_downloaded_from_the_endpoint(probe, hf):
    result, journal, _ = probe
    assert result["e5_available"] is True
    fetched = {
        r["path"].rsplit("/resolve/", 1)[1].split("/", 1)[1]
        for r in journal
        if r["event"] == "request" and r["path"].startswith(f"/{hf.E5_REPO}/resolve/")
    }
    from src.ingestion.embedding_model import REQUIRED_FILES

    assert fetched == set(REQUIRED_FILES)


def test_every_request_reached_a_route_the_mock_knows(probe):
    _, journal, _ = probe
    assert [r for r in journal if r["event"] == "unknown_route"] == []
    assert [r for r in journal if r["event"] == "handler_error"] == []
