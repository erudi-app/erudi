"""What stops a catalog from being published for its rows and their content
(``src.database.catalog_guard``); the ranking's own checks are in ``test_catalog_ranking.py``.

The degraded catalogs are made from the bundled snapshots, the real thing the guard compares.
"""

import copy
import json
from pathlib import Path

import pytest

from src.database import catalog_guard as guard
from src.database import catalog_ranking as ranking

pytestmark = pytest.mark.unit

SNAPSHOTS = Path(__file__).resolve().parents[1] / "src" / "database"


@pytest.fixture(params=guard.FORMATS)
def bundled(request):
    path = SNAPSHOTS / f"catalog_snapshot_{request.param}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def codes(previous, current) -> set:
    reasons = guard.missing_rows(previous, current) + guard.emptied_rows(previous, current)
    return {r.code for r in reasons}


def rows(publisher, count):
    return [{"type": publisher, "link": f"{publisher}/{n}"} for n in range(count)]


PREVIOUS = rows("qwen", 100) + rows("glm", 5) + rows("lucie", 4)


@pytest.mark.parametrize(
    "current, expected",
    [
        (PREVIOUS, set()),
        (rows("qwen", 100) + rows("glm", 5), set()),  # a publisher of a few rows left
        (rows("qwen", 91) + rows("glm", 2), set()),  # the floors themselves
        (rows("qwen", 85) + rows("glm", 5), {"rows"}),
        (rows("qwen", 100) + rows("glm", 1), {"publisher-glm"}),
        (rows("glm", 200), {"publisher-qwen"}),
        ([], {"rows", "publisher-glm", "publisher-qwen"}),
    ],
)
def test_a_catalog_cut_short_by_the_hub_is_not_a_rotation(current, expected):
    assert codes(PREVIOUS, current) == expected
    assert guard.missing_rows([], current) == []


def test_the_bundled_catalogs_pass_against_themselves(bundled):
    assert codes(bundled, bundled) == set()


def test_every_publisher_of_the_real_catalogs_has_its_floor(bundled):
    publishers = {}
    for row in bundled:
        publishers.setdefault(row["type"], []).append(row["link"])
    held = {name: links for name, links in publishers.items() if len(links) >= 5}
    assert len(held) > 10
    for name, links in held.items():
        left = [r for r in bundled if r["link"] not in links[1:]]  # one row of it is left
        assert f"publisher-{guard.slug(name)}" in codes(bundled, left), name


def test_the_best_ranked_models_may_not_all_vanish(bundled):
    ranked = [r for r in bundled if (r["catalog_facts"] or {}).get("ranking")]
    gone = {r["link"] for r in ranked[: len(ranked) * 3 // 4]}
    left = [r for r in bundled if r["link"] not in gone]

    def facts(some):
        return [r["catalog_facts"] for r in some]

    assert "ranked-gone" in {r.code for r in ranking.guard(facts(bundled), facts(left)).reasons}


def _empty(rows, share, change):
    out = copy.deepcopy(rows)
    for row in out[: int(len(out) * share)]:
        change(row)
    return out


def _no_date(row):
    if row["catalog_facts"]:
        row["catalog_facts"]["release_date"] = None


def _no_settings(row):
    if row["generation_hints"]:
        row["generation_hints"]["generation_config"] = None


def _no_lineup(row):
    if row["catalog_facts"]:
        row["catalog_facts"]["lineup"] = None


@pytest.mark.parametrize(
    "change, share, expected",
    [
        (lambda r: r.update(artifact_size_bytes=None), 1.0, {"size"}),
        (_no_date, 1.0, {"date"}),
        (lambda r: r.update(generation_hints=None), 1.0, {"hints", "sampling"}),
        (_no_settings, 1.0, {"sampling"}),
        (_no_lineup, 1.0, {"lineup"}),
        (lambda r: r.update(catalog_facts=None), 1.0, {"date", "lineup"}),
        # A few unread files are ordinary: 2 % of the rows, over the worst of the history.
        (lambda r: r.update(artifact_size_bytes=None), 0.02, set()),
        (_no_date, 0.02, set()),
        (_no_settings, 0.02, set()),
    ],
)
def test_rows_without_what_they_carried_are_not_a_catalog(bundled, change, share, expected):
    assert codes(bundled, _empty(bundled, share, change)) == expected


def test_newly_discovered_releases_do_not_block(bundled):
    """Thirty more rows, a tenth of the catalog, whose publisher states no sampling settings
    and half of them outside the retained families: more rows is no regression."""
    template = next(r for r in bundled if r["catalog_facts"] and r["generation_hints"])
    added = [copy.deepcopy(template) for _ in range(30)]
    for n, row in enumerate(added):
        row["link"] = f"new/{n}"
        row["catalog_facts"].update(base_repo=f"new/{n}", ranking=None, benchmarks=None)
        _no_settings(row)
        if n % 2:
            _no_lineup(row)
    grown = bundled + added
    assert codes(bundled, grown) == set()
    assert not ranking.guard(*([r["catalog_facts"] for r in c] for c in (bundled, grown))).blocked


def test_one_row_repeated_does_not_make_a_catalog(bundled):
    assert "repeated-links" in codes(bundled, bundled[:1] * len(bundled))
    assert codes(bundled, bundled + bundled[:1]) == {"repeated-links"}


def test_acceptances_are_read_by_format_and_code():
    text = "gguf/ranked-lost: the reader: fixed ; mlx/publisher-yi: gone;gguf/rows:yes;"
    assert guard.parse_acceptances(text) == {
        "gguf": {"ranked-lost": "the reader: fixed", "rows": "yes"},
        "mlx": {"publisher-yi": "gone"},
    }


def test_every_code_can_be_named_in_an_acceptance():
    for name in ("Tencent Hy", "gpt-oss", "IBM Granite", "qwen2.5", None):
        code = f"family-{guard.slug(name)}"
        assert guard.parse_acceptances(f"mlx/{code}: why") == {"mlx": {code: "why"}}
