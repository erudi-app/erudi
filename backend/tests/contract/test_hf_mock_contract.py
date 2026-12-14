"""The Hugging Face mock against the real Hub, call for call (plan #739 §5, I11).

The end-to-end suite downloads its models from
``tools/inference-mock/hf_mock_server.py``; a Hub that changes its shapes
would leave the mock answering what the app no longer receives. This test
sends the same requests to the real Hub (anonymously, on a small public GGUF
repository, metadata and headers only: one 10-byte range of a text file, no
weights) and to the mock, and holds the mock's answers to the Hub's:

* JSON bodies: every key the mock sends is one the Hub sends, with the same
  type, recursively (the Hub sends more; a key the Hub omits when it has no
  value, such as ``pipeline_tag``, is compared only when both send it);
* headers: the status, the headers ``huggingface_hub`` reads on each answer
  (``X-Repo-Commit``, ``X-Linked-Etag``, ``X-Linked-Size``, ``ETag``,
  ``Content-Range``, ``Link``, the error code and message) and their form;
* ``huggingface_hub``'s own client on both: the fields Erudi reads off a
  ``model_info`` are filled on both sides.

What the mock does differently on purpose (its README, "The Hugging Face
mock"): its CDN is on its own host, so an LFS redirect points back at it; an
unknown repository also carries ``X-Error-Code: RepoNotFound`` (the Hub's
plain-``https`` 401 is mapped by URL, which a plain-``http`` mock cannot
match); its 429 is shaped after ``huggingface_hub``'s parser, as the Hub
cannot be made to rate-limit on demand.

Marked ``network`` and opt-in (``ERUDI_TEST_NETWORK=1``): it runs in
``quality.yml`` at the release tag, on pull requests that touch
``huggingface_hub`` in ``backend/requirements/`` or the mock, and on
dispatch, never in backend-ci.
"""

from __future__ import annotations

import os
import re
import threading
from urllib.parse import parse_qs, urlsplit

import pytest

from tests._inference_mock import HF_MOCK_SERVER, load

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        not os.environ.get("ERUDI_TEST_NETWORK"),
        reason="hits the live Hugging Face Hub; set ERUDI_TEST_NETWORK=1",
    ),
]

HUB = "https://huggingface.co"
#: A small public GGUF repository: a text-generation pipeline, no library,
#: GGUF weights in LFS. Nothing of it is downloaded but 10 bytes of a text file.
REAL_REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
REAL_WEIGHTS = "qwen2.5-0.5b-instruct-q2_k.gguf"
REAL_SEARCH = "qwen2.5-0.5b-instruct"
EXPAND = ["safetensors", "tags", "pipeline_tag", "gated", "downloads", "likes", "createdAt"]
HEX40 = re.compile(r"^[0-9a-f]{40}$")
QUOTED_SHA256 = re.compile(r'^"[0-9a-f]{64}"$')
QUOTED_OID = re.compile(r'^"[0-9a-f]{40}"$')
LINK_NEXT = re.compile(r'^<(?P<url>[^>]+)>; rel="next"$')


@pytest.fixture(scope="module")
def hf():
    return load(HF_MOCK_SERVER)


@pytest.fixture(scope="module")
def mock(hf, tmp_path_factory):
    server = hf.make_server(hf.Config(fixtures_dir=tmp_path_factory.mktemp("hf-contract")))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def http():
    import httpx

    # Anonymous on purpose: no token, whatever the environment holds.
    with httpx.Client(follow_redirects=False, timeout=30, trust_env=False) as client:
        yield client


@pytest.fixture(scope="module")
def pair(hf, mock, http):
    """``get(real_path, mock_path, ...)`` -> (real response, mock response)."""

    def get(real_path, mock_path, method="GET", real=None, fake=None, **common):
        """``real``/``fake``: request options for one side only (a query, a
        form naming that side's files); ``common``: for both."""
        answer = http.request(method, HUB + real_path, **{**common, **(real or {})})
        mocked = http.request(method, mock.base_url + mock_path, **{**common, **(fake or {})})
        return answer, mocked

    return get


def _type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def assert_shape_within(fake, real, where="$", optional=()):
    """Every key of ``fake`` is a key of ``real`` with the same type, down the tree."""
    assert _type(fake) == _type(real) or real is None, f"{where}: {_type(fake)} vs {_type(real)}"
    if isinstance(fake, dict):
        for key, value in fake.items():
            if key not in real:
                assert key in optional, f"{where}.{key}: the Hub does not send it"
                continue
            assert_shape_within(value, real[key], f"{where}.{key}")
    elif isinstance(fake, list) and fake and real:
        merged = {}
        if all(isinstance(item, dict) for item in real):
            for item in real:
                for key, value in item.items():
                    merged.setdefault(key, value)
            for i, item in enumerate(fake):
                assert_shape_within(item, merged, f"{where}[{i}]", optional)
        else:
            assert_shape_within(fake[0], real[0], f"{where}[0]", optional)


def _reference_weights(hf, mock):
    return next(f for f in mock.repos[hf.REFERENCE_REPO].files.values() if f.lfs)


# Keys the Hub sends only when they hold a value.
OPTIONAL_INFO_KEYS = ("pipeline_tag", "library_name", "gguf", "safetensors")


def test_the_search_answers_the_same_items_and_pagination(pair):
    query = {"filter": "gguf", "sort": "downloads", "limit": 2, "expand": EXPAND}
    real, fake = pair(
        "/api/models",
        "/api/models",
        real={"params": {**query, "search": REAL_SEARCH}},
        # What the end-to-end search types.
        fake={"params": {**query, "search": "erudi fixture"}},
    )
    assert real.status_code == fake.status_code == 200
    assert fake.json() and real.json()
    assert_shape_within(fake.json(), real.json(), "$", OPTIONAL_INFO_KEYS)
    for response in (real, fake):
        link = LINK_NEXT.match(response.headers["Link"])
        assert link, response.headers.get("Link")
        url = urlsplit(link.group("url"))
        assert url.path == "/api/models" and "cursor" in parse_qs(url.query)


def test_model_info_with_blobs(pair, hf):
    real, fake = pair(
        f"/api/models/{REAL_REPO}", f"/api/models/{hf.REFERENCE_REPO}", params={"blobs": "true"}
    )
    assert real.status_code == fake.status_code == 200
    assert_shape_within(fake.json(), real.json(), "$", OPTIONAL_INFO_KEYS)
    for body in (real.json(), fake.json()):
        assert HEX40.match(body["sha"])
        lfs = [s for s in body["siblings"] if s["rfilename"].endswith(".gguf")]
        assert lfs and all(set(s["lfs"]) == {"sha256", "size", "pointerSize"} for s in lfs)
        assert all(
            HEX40.match(s["blobId"]) and isinstance(s["size"], int) for s in body["siblings"]
        )


def test_model_info_by_revision(pair, hf):
    real, fake = pair(
        f"/api/models/{REAL_REPO}/revision/main", f"/api/models/{hf.REFERENCE_REPO}/revision/main"
    )
    assert real.status_code == fake.status_code == 200
    assert_shape_within(fake.json(), real.json(), "$", OPTIONAL_INFO_KEYS)


@pytest.mark.parametrize("expand", ["gguf", "siblings"])
def test_model_info_with_one_expanded_property(pair, hf, expand):
    real, fake = pair(
        f"/api/models/{REAL_REPO}", f"/api/models/{hf.REFERENCE_REPO}", params={"expand": expand}
    )
    assert real.status_code == fake.status_code == 200
    assert set(fake.json()) == set(real.json()) == {"_id", "id", expand}
    assert_shape_within(fake.json(), real.json())


def test_the_recursive_tree(pair, hf):
    params = {"recursive": "true", "expand": "false"}
    real, fake = pair(
        f"/api/models/{REAL_REPO}/tree/main",
        f"/api/models/{hf.REFERENCE_REPO}/tree/main",
        params=params,
    )
    assert real.status_code == fake.status_code == 200
    real_files = [e for e in real.json() if e["type"] == "file"]
    for entry in fake.json():
        assert entry["type"] in ("file", "directory")
        if entry["type"] == "file":
            assert_shape_within(entry, {k: v for e in real_files for k, v in e.items()}, "$.file")
    lfs = [e for e in fake.json() if "lfs" in e]
    real_lfs = [e for e in real_files if "lfs" in e]
    assert set(lfs[0]["lfs"]) == set(real_lfs[0]["lfs"])


def test_paths_info_answers_the_existing_paths(pair, hf, mock):
    weights = _reference_weights(hf, mock)
    real, fake = pair(
        f"/api/models/{REAL_REPO}/paths-info/main",
        f"/api/models/{hf.REFERENCE_REPO}/paths-info/main",
        method="POST",
        real={"data": {"paths": [REAL_WEIGHTS, "README.md", "nope.bin"], "expand": "false"}},
        fake={"data": {"paths": [weights.path, "README.md", "nope.bin"], "expand": "false"}},
    )
    assert real.status_code == fake.status_code == 200
    assert [e["path"] for e in real.json()] == [REAL_WEIGHTS, "README.md"]
    assert [e["path"] for e in fake.json()] == [weights.path, "README.md"]
    for got, expected in zip(fake.json(), real.json()):
        assert_shape_within(got, expected)


def test_resolve_of_an_lfs_file(pair, hf, mock):
    weights = _reference_weights(hf, mock)
    real, fake = pair(
        f"/{REAL_REPO}/resolve/main/{REAL_WEIGHTS}",
        f"/{hf.REFERENCE_REPO}/resolve/main/{weights.path}",
        method="HEAD",
    )
    assert real.status_code == fake.status_code == 302
    for response in (real, fake):
        assert HEX40.match(response.headers["X-Repo-Commit"])
        assert QUOTED_SHA256.match(response.headers["X-Linked-Etag"])
        assert response.headers["X-Linked-Size"].isdigit()
        assert response.headers["Accept-Ranges"] == "bytes"
        assert urlsplit(response.headers["Location"]).scheme in ("http", "https")


def test_resolve_of_a_text_file_and_a_range_of_it(pair, hf, http, mock):
    real, fake = pair(
        f"/{REAL_REPO}/resolve/main/.gitattributes",
        f"/{hf.REFERENCE_REPO}/resolve/main/.gitattributes",
        method="HEAD",
    )
    assert real.status_code == fake.status_code == 307
    for response, base in ((real, HUB), (fake, mock.base_url)):
        assert response.headers["Location"].startswith("/api/resolve-cache/models/")
        assert QUOTED_OID.match(response.headers["X-Linked-Etag"])
        assert HEX40.match(response.headers["X-Repo-Commit"])
        ranged = http.get(base + response.headers["Location"], headers={"Range": "bytes=0-9"})
        assert ranged.status_code == 206
        assert re.match(r"^bytes 0-9/\d+$", ranged.headers["Content-Range"])
        assert ranged.headers["Content-Length"] == "10" and len(ranged.content) == 10
        assert QUOTED_OID.match(ranged.headers["ETag"])
        assert ranged.headers["X-Repo-Commit"] == response.headers["X-Repo-Commit"]


def test_a_missing_file(pair, hf):
    real, fake = pair(
        f"/{REAL_REPO}/resolve/main/generation_config.json",
        f"/{hf.REFERENCE_REPO}/resolve/main/generation_config.json",
        method="HEAD",
    )
    assert real.status_code == fake.status_code == 404
    for response in (real, fake):
        assert response.headers["X-Error-Code"] == "EntryNotFound"
        assert HEX40.match(response.headers["X-Repo-Commit"])


def test_an_unknown_repository(pair):
    real, fake = pair(
        "/api/models/erudi-nobody/nothing-here", "/api/models/erudi-nobody/nothing-here"
    )
    assert real.status_code == fake.status_code == 401
    assert real.headers["X-Error-Message"] == fake.headers["X-Error-Message"]
    assert real.json() == fake.json()


def test_an_unknown_revision(pair, hf):
    zeros = "0" * 40
    real, fake = pair(
        f"/api/models/{REAL_REPO}/revision/{zeros}",
        f"/api/models/{hf.REFERENCE_REPO}/revision/{zeros}",
    )
    assert real.status_code == fake.status_code == 404
    assert real.headers["X-Error-Code"] == fake.headers["X-Error-Code"] == "RevisionNotFound"
    assert real.json() == fake.json()


def test_the_agent_harness_registry(pair):
    real, fake = pair("/api/agent-harnesses", "/api/agent-harnesses")
    assert real.status_code == fake.status_code == 200
    assert set(real.json()) == set(fake.json())


def test_huggingface_hub_reads_the_same_fields_from_both(hf, mock):
    from huggingface_hub import HfApi

    for endpoint, repo in ((HUB, REAL_REPO), (mock.base_url, hf.REFERENCE_REPO)):
        info = HfApi(endpoint=endpoint, token=False).model_info(repo, files_metadata=True)
        assert info.sha and info.tags and info.pipeline_tag == "text-generation"
        assert info.created_at is not None and info.downloads is not None
        assert all(s.size is not None for s in info.siblings)
        assert any(s.lfs is not None and s.lfs.sha256 for s in info.siblings)
        gguf = HfApi(endpoint=endpoint, token=False).model_info(repo, expand=["gguf"]).gguf
        assert {"architecture", "context_length"} <= set(gguf)
