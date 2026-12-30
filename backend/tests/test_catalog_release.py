"""The catalog's publication (``scripts/ci/catalog_release.py``) and its way back into the
repository (``scripts/dev/pull_catalog.py``), against a local GitHub.

What must hold whatever fails: a reader finds a whole verified catalog or none, a run that
stops leaves the last publication readable, and old content never comes back as new."""

import base64
import json
import shutil
import time
from pathlib import Path

import pytest

from src.core import catalog_trust as trust
from tests._fake_catalog_release import REPO, Key, fake_github, load_script

catalog_release = load_script("ci/catalog_release.py")
pull_catalog = load_script("dev/pull_catalog.py")
release_api = catalog_release.release_api

pytestmark = pytest.mark.unit

BUNDLED = Path(__file__).resolve().parents[1] / "src" / "database"
T0 = 1_790_000_000
DAY = 24 * 3600
POINTER = trust.MANIFEST_NAME


@pytest.fixture
def github():
    with fake_github() as github:
        yield github


@pytest.fixture
def key(monkeypatch):
    key = Key()
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (key.public,))
    return key


@pytest.fixture
def api(github):
    return release_api.ReleaseApi(REPO, api_url=github.url)


def rows(mark: str) -> list:
    row = {"name": f"Modèle {mark}", "link": f"org/{mark}", "type": "x", "is_base": True}
    return [{**row, "catalog_facts": None}]


@pytest.fixture
def built(tmp_path):
    """What the build legs hand over: each format's snapshot and the time it was built at."""

    def write(mlx_at: int, gguf_at: int, mark: str = "a") -> Path:
        folder = tmp_path / f"built-{mlx_at}-{gguf_at}-{mark}"
        folder.mkdir(exist_ok=True)
        for name, at in (("mlx", mlx_at), ("gguf", gguf_at)):
            text = json.dumps(rows(mark + name), ensure_ascii=False, indent=1)
            (folder / f"catalog_snapshot_{name}.json").write_text(text, encoding="utf-8")
            (folder / f"built_at_{name}").write_text(f"{at}\n", encoding="ascii")
        return folder

    return write


@pytest.fixture
def publish(github, api, key, built, tmp_path):
    def run(mlx_at: int, gguf_at: int | None = None, mark: str = "a", signer=None, started=None):
        now = T0 + 1_000_000
        github.runs[1] = trust.generated_at(now - DAY if started is None else started)
        source = built(mlx_at, gguf_at or mlx_at, mark)
        packed = tmp_path / f"packed-{source.name}"
        catalog_release.pack(source, packed)
        signature = (signer or key).sign((packed / "to-sign").read_bytes())
        return catalog_release.publish(
            api,
            packed,
            signature,
            1,
            site_url=github.url,
            now=lambda: now,
            wait=lambda _s: None,
        )

    return run


def assets_of(*sequences: int) -> list:
    return sorted(
        [POINTER]
        + [f"catalog-{s}.manifest" for s in sequences]
        + [f"catalog-{s}.json.gz" for s in sequences]
    )


# ---------------------------------------------------------------- pack


def test_a_catalog_is_as_old_as_its_oldest_format(built, tmp_path):
    manifest = catalog_release.pack(built(T0 + 50, T0), tmp_path / "out")
    assert (manifest.sequence, manifest.generated_at) == (T0, "2026-09-21T14:13:20Z")
    to_sign = (tmp_path / "out" / "to-sign").read_bytes()
    assert to_sign == trust.CONTEXT + (tmp_path / "out" / "manifest.json").read_bytes()


def test_the_same_build_packs_to_the_same_bytes(built, tmp_path):
    source = built(T0, T0)
    first, again = (catalog_release.pack(source, tmp_path / n) for n in ("one", "two"))
    assert first == again


def test_a_build_without_rows_is_not_packed(built, tmp_path):
    source = built(T0, T0)
    (source / "catalog_snapshot_mlx.json").write_text("[]", encoding="utf-8")
    with pytest.raises(trust.CatalogRefused):
        catalog_release.pack(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- publish


def test_the_manifest_apps_read_is_written_last(github, publish):
    manifest, formats = publish(T0)
    assert github.writes == [
        ("upload", f"catalog-{T0}.json.gz"),
        ("upload", f"catalog-{T0}.manifest"),
        ("upload", catalog_release.NEXT_NAME),
        ("rename", POINTER),
    ]
    assert trust.open_manifest(github.asset(POINTER)) == manifest
    assert trust.open_payload(manifest, github.asset(manifest.payload)) == formats
    assert formats["mlx"] == rows("amlx")


def test_the_last_publications_are_kept_and_the_older_ones_pruned(github, publish):
    github.store("catalog-5.json.gz", b"left by a publication cut before its manifest")
    github.store("readme.txt", b"not the catalog's")
    for step in range(5):
        publish(T0 + step)
    assert github.names == sorted([*assets_of(T0 + 2, T0 + 3, T0 + 4), "readme.txt"])
    assert trust.open_manifest(github.asset(POINTER)).sequence == T0 + 4


def test_running_an_older_run_again_publishes_nothing(github, publish):
    publish(T0)
    publish(T0 + 10)
    github.writes.clear()
    with pytest.raises(catalog_release.Refused, match="a newer catalog is published"):
        publish(T0)
    # One leg built again weeks later: the other's old rows do not pass for new ones.
    with pytest.raises(catalog_release.Refused, match="a newer catalog is published"):
        publish(T0, T0 + 500_000)
    assert github.writes == []


def test_publishing_the_same_run_again_changes_nothing(github, publish):
    first = publish(T0)
    github.writes.clear()
    assert publish(T0) == first
    assert github.writes == []


def test_another_content_under_a_published_sequence_is_refused(github, publish):
    publish(T0)
    github.writes.clear()
    with pytest.raises(catalog_release.Refused, match="another catalog is published"):
        publish(T0, T0 + 60, mark="b")
    assert github.writes == []


def test_apps_miss_the_manifest_between_two_calls_only(github, publish):
    publish(T0)
    github.writes.clear()
    publish(T0 + 10)
    assert github.writes[2:5] == [
        ("upload", catalog_release.NEXT_NAME),
        ("delete", POINTER),
        ("rename", POINTER),
    ]


def test_a_run_first_started_more_than_a_day_ago_publishes_nothing(github, publish):
    """Its re-run builds again: a new sequence, but the code and the acceptances of then."""
    now = T0 + 1_000_000
    with pytest.raises(catalog_release.Refused, match="more than a day ago"):
        publish(now - 60, started=now - DAY - 1)
    assert github.writes == []
    publish(now - 60, started=now - DAY)


@pytest.mark.parametrize("cut", [False, True])
def test_an_upload_github_drops_is_tried_again(github, publish, cut):
    github.failures[("PATCH", catalog_release.NEXT_NAME)] = 2
    for name in (f"catalog-{T0}.json.gz", f"catalog-{T0}.manifest", catalog_release.NEXT_NAME):
        github.failures[("POST", name)] = 2
        if cut:
            github.cut_uploads.add(name)
    publish(T0)
    assert github.names == assets_of(T0)
    assert all(a["state"] == "uploaded" for a in github.release["assets"])


def test_a_publication_cut_at_the_swap_stays_readable_and_is_finished_by_a_second_run(
    github, api, publish
):
    publish(T0)
    github.failures[("PATCH", catalog_release.NEXT_NAME)] = 99
    with pytest.raises(release_api.ApiError):
        publish(T0 + 10, mark="b")
    assert POINTER not in github.names
    # No usable manifest under the name apps read, but the numbered ones are whole: the next
    # build is held to the latest, never to the bundled snapshots.
    manifest, formats = catalog_release.published(api, github.release)
    assert (manifest.sequence, formats["mlx"]) == (T0 + 10, rows("bmlx"))
    github.failures.clear()
    with pytest.raises(catalog_release.Refused, match="a newer catalog is published"):
        publish(T0 + 5)
    publish(T0 + 10, mark="b")
    assert github.names == assets_of(T0, T0 + 10)
    assert trust.open_manifest(github.asset(POINTER)).sequence == T0 + 10


def test_a_first_publication_cut_before_its_manifest_was_never_one(github, api, publish):
    github.failures[("POST", f"catalog-{T0}.manifest")] = 99
    with pytest.raises(release_api.ApiError):
        publish(T0)
    assert catalog_release.published(api, github.release) is None


def test_a_numbered_manifest_above_the_one_apps_read_counts(github, publish):
    """The publication was cut before the swap: its sequence is taken all the same."""
    publish(T0)
    github.failures[("POST", catalog_release.NEXT_NAME)] = 99
    with pytest.raises(release_api.ApiError):
        publish(T0 + 10)
    github.failures.clear()
    github.writes.clear()
    assert trust.open_manifest(github.asset(POINTER)).sequence == T0
    with pytest.raises(catalog_release.Refused, match="a newer catalog is published"):
        publish(T0 + 5)
    assert github.writes == []


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("suffix", ["{}.json.gz", "{}.manifest", "manifest.next"])
def test_an_asset_that_does_not_read_back_is_removed_and_the_next_run_recovers(
    github, api, publish, suffix, first
):
    """A first publication leaves no manifest apps read: a broken one left on the release
    would stop every later build at its first step."""
    if not first:
        publish(T0)
    name = "catalog-" + suffix.format(T0 + 10)
    github.corrupt.add(name)
    with pytest.raises(catalog_release.Refused, match="does not read back"):
        publish(T0 + 10)
    assert name not in github.names
    assert (POINTER in github.names) is not first
    github.corrupt.clear()
    catalog_release.published(api, github.release)  # the next build's first step
    publish(T0 + 20)
    assert trust.open_manifest(github.asset(POINTER)).sequence == T0 + 20
    publish(T0 + 30)


def test_a_release_made_the_latest_during_the_run_is_not_pointed_at(github, publish):
    def edited(kind, name):
        if name.endswith(".manifest"):
            github.latest = "catalog"

    publish(T0)
    github.on_write = edited
    with pytest.raises(catalog_release.Refused, match="is the repository's latest one"):
        publish(T0 + 10)
    assert trust.open_manifest(github.asset(POINTER)).sequence == T0


@pytest.mark.parametrize("name", [POINTER, f"catalog-{T0}.json.gz"])
def test_a_public_answer_cut_short_is_asked_again(github, publish, name):
    github.cut_downloads[name] = 2
    publish(T0)
    assert github.cut_downloads[name] == 0


def test_the_run_fails_when_the_public_address_does_not_serve_it(github, publish):
    github.hidden.add(POINTER)
    with pytest.raises(catalog_release.Refused, match="does not serve the new catalog"):
        publish(T0)


def test_a_signature_of_another_key_publishes_nothing(github, publish):
    with pytest.raises(catalog_release.Refused, match="CATALOG_SIGNING_KEY"):
        publish(T0, signer=Key())
    assert github.writes == []


def test_without_a_committed_key_nothing_is_published(github, publish, monkeypatch):
    signer = Key()
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", ())
    with pytest.raises(catalog_release.Refused, match="no public key"):
        publish(T0, signer=signer)
    assert github.writes == []


def test_a_catalog_from_the_future_would_refuse_every_later_one(github, publish):
    with pytest.raises(catalog_release.Refused, match="in the future"):
        publish(T0 + 1_000_000 + 3600)  # an hour: the apps would take it
    assert github.writes == []


def _break_release(github, how: str) -> None:
    if how == "missing":
        github.release = None
    elif how == "latest":
        github.latest = "catalog"
    else:
        github.release.update({"draft": {"draft": True}, "stable": {"prerelease": False}}[how])


RELEASE_STATES = [
    ("missing", "the maintainer creates it once"),
    ("draft", "is a draft"),
    ("stable", "not marked as a prerelease"),
    ("latest", "is the repository's latest one"),
]


@pytest.mark.parametrize("how, why", RELEASE_STATES)
def test_nothing_is_written_on_a_release_updates_could_read(github, publish, how, why):
    """electron-updater reads `releases/latest`: the catalog there would break every update."""
    _break_release(github, how)
    with pytest.raises(catalog_release.Refused, match=why):
        publish(T0)
    assert github.writes == []


def test_a_repository_without_a_latest_release_publishes(github, publish):
    github.latest = None
    publish(T0)
    assert github.names == assets_of(T0)


def test_the_command_says_why_nothing_was_published(
    github, built, key, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("GITHUB_API_URL", github.url)
    packed, summary = tmp_path / "packed", tmp_path / "summary.md"
    assert catalog_release.main(["pack", "--built", str(built(T0, T0)), "--out", str(packed)]) == 0
    signature = base64.b64encode(Key().sign((packed / "to-sign").read_bytes())).decode()
    github.runs[5] = trust.generated_at(int(time.time()))
    argv = ["publish", "--repo", REPO, "--run-id", "5", "--packed", str(packed)]
    argv += ["--signature", signature, "--summary", str(summary)]
    assert catalog_release.main(argv) == 1
    assert "::error title=Catalog not published::" in capsys.readouterr().out
    assert "CATALOG_SIGNING_KEY" in summary.read_text(encoding="utf-8")


# ---------------------------------------------------------------- pull_catalog


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "database"
    folder.mkdir()
    return folder


def version(folder: Path) -> dict:
    return json.loads((folder / pull_catalog.VERSION).read_text(encoding="utf-8"))


def test_pulling_writes_the_snapshots_byte_for_byte_as_the_build_does(
    github, api, key, folder, tmp_path
):
    source = tmp_path / "built"
    source.mkdir()
    for name in trust.FORMATS:
        shutil.copy(BUNDLED / f"catalog_snapshot_{name}.json", source)
        (source / f"built_at_{name}").write_text(str(T0), encoding="ascii")
    packed = tmp_path / "packed"
    catalog_release.pack(source, packed)
    signature = key.sign((packed / "to-sign").read_bytes())
    github.runs[1] = trust.generated_at(T0)
    catalog_release.publish(api, packed, signature, 1, site_url=github.url, now=lambda: T0)

    manifest = pull_catalog.pull(api, folder)
    assert version(folder) == {"sequence": T0, "generated_at": manifest.generated_at}
    for name in trust.FORMATS:
        file = f"catalog_snapshot_{name}.json"
        assert json.loads((folder / file).read_bytes()) == json.loads((BUNDLED / file).read_bytes())
        assert (folder / file).read_bytes() == (BUNDLED / file).read_bytes().replace(b"\r\n", b"\n")


def test_pulling_twice_is_the_same_and_an_older_catalog_is_refused(github, api, publish, folder):
    publish(T0)
    pull_catalog.pull(api, folder)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    pull_catalog.pull(api, folder)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    at = {"sequence": T0 + 1, "generated_at": trust.generated_at(T0 + 1)}
    (folder / pull_catalog.VERSION).write_text(json.dumps(at), encoding="utf-8")
    with pytest.raises(trust.CatalogRefused, match="older"):
        pull_catalog.pull(api, folder)
    assert version(folder) == at


@pytest.mark.parametrize("name", [POINTER, f"catalog-{T0}.json.gz"])
def test_nothing_is_written_from_a_release_somebody_altered(github, api, publish, folder, name):
    publish(T0)
    data = github.asset(name)
    github.remove(name)
    github.store(name, data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(trust.CatalogRefused):
        pull_catalog.pull(api, folder)
    assert list(folder.iterdir()) == []


def test_a_failed_write_leaves_the_three_files_as_they_were(
    github, api, publish, folder, monkeypatch
):
    publish(T0)
    pull_catalog.pull(api, folder)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    publish(T0 + 10, mark="b")
    # A signed name no file can hold: half a surrogate pair.
    broken = {"mlx": rows("b"), "gguf": [{**rows("b")[0], "name": "\ud800"}]}
    manifest = trust.open_manifest(github.asset(POINTER))
    monkeypatch.setattr(catalog_release, "published", lambda *_: (manifest, broken))
    with pytest.raises(UnicodeError):
        pull_catalog.pull(api, folder)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_an_oversized_asset_is_not_downloaded(github, api, publish, folder):
    publish(T0)
    (pointer,) = [a for a in github.release["assets"] if a["name"] == POINTER]
    pointer["size"] = trust.MAX_MANIFEST_BYTES + 1
    with pytest.raises(catalog_release.Refused, match="bytes, not 1 to"):
        pull_catalog.pull(api, folder)


@pytest.mark.parametrize("how, why", RELEASE_STATES)
def test_the_weekly_build_stops_at_once_on_a_release_not_ready(github, api, key, folder, how, why):
    _break_release(github, how)
    with pytest.raises(catalog_release.Refused, match=why):
        pull_catalog.pull(api, folder)


@pytest.mark.parametrize("flags, code", [([], 1), (["--if-published"], 0)])
def test_before_the_first_publication_the_bundled_snapshots_stand(
    github, key, folder, monkeypatch, capsys, flags, code
):
    monkeypatch.setenv("GITHUB_API_URL", github.url)
    monkeypatch.setattr(pull_catalog, "SNAPSHOTS", folder)
    assert pull_catalog.main(flags) == code
    assert "Nothing is published yet" in capsys.readouterr().out
    assert list(folder.iterdir()) == []


def test_without_a_committed_key_the_weekly_build_stops_with_the_reason(
    github, monkeypatch, capsys
):
    monkeypatch.setenv("GITHUB_API_URL", github.url)
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", ())
    assert pull_catalog.main(["--if-published"]) == 1
    out = capsys.readouterr().out
    assert "no public key is committed" in out and "docs/dev/catalog-publication.md" in out


# ---------------------------------------------------------------- before the key exists


def test_without_a_key_the_weekly_run_ends_well_and_a_dispatch_does_not(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", ())
    output = tmp_path / "output"

    def ready(event):
        output.write_text("", encoding="utf-8")
        code = catalog_release.main(["ready", "--event", event, "--output", str(output)])
        return code, output.read_text(encoding="utf-8"), capsys.readouterr().out

    code, out, said = ready("schedule")
    assert (code, out) == (0, "ready=false\n")
    assert said.startswith("::notice title=Catalog not published::no public key is committed")
    code, out, said = ready("workflow_dispatch")
    assert (code, out) == (1, "")
    assert said.startswith("::error title=Catalog not published::no public key is committed")
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (Key().public,))
    for event in ("schedule", "workflow_dispatch"):
        assert ready(event) == (0, "ready=true\n", "")
