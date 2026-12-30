"""The catalog ranking (``src.database.catalog_ranking``): the league, the reading of the
catalog's cards, the publication guard and its place in the snapshot build.

The cards are the recorded ones of ``tests/fixtures/benchmark_cards/`` (see
``test_benchmark_reader.py``); nothing here touches the network.
"""

import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.core import catalog_trust, config
from src.database import catalog_ranking as cr
from src.database import catalog_snapshot as snap
from src.database.benchmark_vocab import CODE, MATHS, REASONING
from src.database.seed import Database_Seeder
from src.engines.base_engine import BaseEngine
from src.entities.Llm import Llm
from tests._fake_catalog_release import REPO, Key, fake_github, load_script

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).parent / "fixtures"
CARDS = FIXTURES / "benchmark_cards"
PUBLISHERS = json.loads((CARDS / "publishers.json").read_text(encoding="utf-8"))
ORACLE = json.loads((FIXTURES / "benchmark_oracle.json").read_text(encoding="utf-8"))
SNAPSHOTS = Path(__file__).resolve().parents[1] / "src" / "database"


def oracle_values() -> dict:
    out: dict = {}
    for bench, per_model in ORACLE["values"].items():
        for model, value in per_model.items():
            out.setdefault(model, {})[bench] = value
    return out


class RecordedCards:
    """``CardSource`` over the recorded cards; ``status`` overrides one card's fetch."""

    def __init__(self, status=None):
        self.status = status or {}
        self.asked = []

    def publisher_repos(self, org):
        return PUBLISHERS.get(org)

    def readme(self, repo):
        self.asked.append(repo)
        if repo in self.status:
            status = self.status[repo]
            return cr.CardFetch(status, error="HTTPError" if status == cr.CARD_FAILED else None)
        path = CARDS / (repo.replace("/", "__", 1) + ".md")
        if not path.exists():
            return cr.CardFetch(cr.CARD_MISSING)
        with open(path, encoding="utf-8", newline="") as f:
            return cr.CardFetch(cr.CARD_READ, f.read())

    def eval_files(self, repo):
        return {}


def row(repo, family, kind="general"):
    return SimpleNamespace(
        catalog_facts={"base_repo": repo, "family": family, "kind": kind, "moe": False}
    )


ORACLE_FAMILIES = {
    "Qwen": "Qwen",
    "google": "Gemma",
    "ibm-granite": "IBM Granite",
    "mistralai": "Mistral",
}


def oracle_rows():
    return [row(repo, ORACLE_FAMILIES[repo.split("/")[0]]) for repo in ORACLE["repos"].values()]


# ---------------------------------------------------------------- the league


def test_the_league_reproduces_the_prototype_standings():
    standings = cr.league(oracle_values())
    for model, want in ORACLE["league"].items():
        got = standings[model]
        assert (got.rating, got.points, got.rounds) == (
            want["rating"],
            pytest.approx(want["points"]),
            want["rounds"],
        ), model
    podium = sorted(standings, key=lambda m: standings[m].position)[:3]
    assert podium == ["Qwen3.5 9B", "Gemma 4 12B", "Granite 4.2 8B"]
    assert sorted(s.position for s in standings.values()) == list(range(1, 11))


def test_the_league_is_deterministic_whatever_the_input_order():
    values = oracle_values()
    reference = cr.league(values)
    rng = random.Random(7)
    for _ in range(5):
        models = list(values)
        rng.shuffle(models)
        shuffled = {}
        for m in models:
            benches = list(values[m].items())
            rng.shuffle(benches)
            shuffled[m] = dict(benches)
        assert cr.league(shuffled) == reference


def test_a_round_is_shared_by_the_share_of_benchmarks_won_and_a_missing_one_counts_for_none():
    a = {"MMLU-Pro": 80.0, "GPQA Diamond": 60.0, "AIME 2025": 70.0, "SWE-bench Pro": 10.0}
    b = {"MMLU-Pro": 70.0, "GPQA Diamond": 60.0, "AIME 2025": 75.0, "IFEval": 90.0}
    rounds = cr.play_match(a, b)
    assert [(r.capability, r.share) for r in rounds] == [(REASONING, 0.75), (MATHS, 0.0)]
    # IFEval and SWE-bench Pro were published by one of them only: no round of their own.
    assert CODE not in {r.capability for r in rounds}


def test_equal_strengths_share_a_position():
    same = {"MMLU-Pro": 80.0, "IFEval": 80.0, "AIME 2025": 80.0}
    low = {b: v - 10 for b, v in same.items()}
    standings = cr.league(
        {
            "z": dict(same),
            "a": dict(same),
            "m": dict(low),
            "top": {b: v + 10 for b, v in same.items()},
        }
    )
    assert {m: s.position for m, s in standings.items()} == {"top": 1, "a": 2, "z": 2, "m": 4}


def test_a_model_without_a_shared_benchmark_sits_at_the_prior():
    standings = cr.league(
        {
            "a": {"MMLU-Pro": 80.0, "IFEval": 80.0, "AIME 2025": 80.0},
            "b": {"MMLU-Pro": 70.0, "IFEval": 70.0, "AIME 2025": 70.0},
            "loner": {"SWE-bench Pro": 50.0, "BFCL v4": 50.0, "AA-LCR": 50.0},
        }
    )
    assert standings["loner"].rounds == 0 and standings["loner"].rating == 1000
    assert standings["a"].position == 1 and standings["b"].position == 3
    # The prior keeps a model that lost every round finite.
    assert standings["b"].rating < 1000 < standings["a"].rating


@pytest.mark.parametrize(
    "values, eligible",
    [
        ({"MMLU-Pro": 1, "AIME 2025": 1, "SWE-bench Pro": 1}, True),  # 3 capabilities
        ({"MMLU-Pro": 1, "GPQA Diamond": 1, "AIME 2025": 1, "AIME 2024": 1}, False),
        ({"MMLU-Pro": 1, "GPQA Diamond": 1, "HLE": 1, "AIME 2025": 1, "AIME 2024": 1}, True),
        ({}, False),
    ],
)
def test_a_model_is_ranked_with_three_capabilities_or_five_benchmarks(values, eligible):
    assert cr.is_eligible(values) is eligible


# ---------------------------------------------------------------- reading the catalog


def test_rank_catalog_reads_the_cards_and_writes_benchmarks_and_ranking_into_the_facts():
    rows = oracle_rows()
    run = cr.rank_catalog(rows, RecordedCards())
    facts = {r.catalog_facts["base_repo"]: r.catalog_facts for r in rows}
    qwen = facts["Qwen/Qwen3.5-9B"]
    assert qwen["benchmarks"]["values"]["MMLU-Pro"] == 82.5
    assert len(qwen["benchmarks"]["card_sha256"]) == 64
    assert qwen["benchmarks"]["context"] == {"single_size": False, "undated_sibling": False}
    assert list(qwen["benchmarks"]["values"]) == sorted(qwen["benchmarks"]["values"])
    # The refused aliases leave the Ministral Reasoning cards 3 values on 2 capabilities:
    # read, not ranked.
    ministral = facts["mistralai/Ministral-3-8B-Reasoning-2512"]
    assert sorted(ministral["benchmarks"]["values"]) == ["AIME 2024", "AIME 2025", "GPQA Diamond"]
    assert ministral["ranking"] is None
    ranked = {repo: f["ranking"] for repo, f in facts.items() if f["ranking"]}
    order = sorted(ranked, key=lambda repo: ranked[repo]["position"])
    # Without Ministral and the two refused values, Granite 4.2 8B (GPQA refused) passes
    # Gemma 4 12B, and Granite 4.2 3B passes Qwen3.5 4B.
    assert [(repo, ranked[repo]["rating"]) for repo in order] == [
        ("Qwen/Qwen3.5-9B", 1287),
        ("ibm-granite/granite-4.2-8b", 1270),
        ("google/gemma-4-12B-it", 1264),
        ("ibm-granite/granite-4.2-3b", 1018),
        ("Qwen/Qwen3.5-4B", 996),
        ("google/gemma-4-E4B-it", 836),
        ("google/gemma-4-E2B-it", 329),
    ]
    assert ranked["Qwen/Qwen3.5-9B"] == {
        "position": 1,
        "rating": 1287,
        "points": 22.75,
        "rounds": 29,
    }
    assert sum(len(f["benchmarks"]["values"]) for f in facts.values()) == 119
    assert dict(run.refused_aliases) == {
        "GPQA -> GPQA Diamond": 2,
        "LiveCodeBench -> LiveCodeBench v6": 3,
    }


def test_rank_catalog_reads_only_general_models_of_the_retained_families():
    rows = [
        row("Qwen/Qwen3.5-9B", "Qwen"),
        row("Qwen/Qwen3-Coder-30B-A3B-Instruct", "Qwen", kind="coder"),
        row("microsoft/Phi-4", None),
    ]
    rows.append(SimpleNamespace(catalog_facts=None))
    source = RecordedCards()
    cr.rank_catalog(rows, source)
    assert source.asked == ["Qwen/Qwen3.5-9B"]
    for r in rows[1:3]:
        assert r.catalog_facts["benchmarks"] is None and r.catalog_facts["ranking"] is None
    assert rows[3].catalog_facts is None


def test_a_card_not_served_is_a_hole_named_in_the_summary():
    rows = oracle_rows() + [row("meta-llama/Llama-3.3-70B-Instruct", "Llama")]
    source = RecordedCards(
        {"meta-llama/Llama-3.3-70B-Instruct": cr.CARD_GATED, "Qwen/Qwen3.5-4B": cr.CARD_FAILED}
    )
    run = cr.rank_catalog(rows, source)
    facts = {r.catalog_facts["base_repo"]: r.catalog_facts for r in rows}
    assert facts["meta-llama/Llama-3.3-70B-Instruct"]["benchmarks"] is None
    assert facts["Qwen/Qwen3.5-4B"]["benchmarks"] is None
    text = "\n".join(run.summary_lines())
    assert "meta-llama/Llama-3.3-70B-Instruct (gated)" in text
    assert "Qwen/Qwen3.5-4B (failed: HTTPError)" in text


def test_a_publisher_that_cannot_be_listed_is_read_strictly_and_named():
    class Unlisted(RecordedCards):
        def publisher_repos(self, org):
            return None

    repo = "XiaomiMiMo/MiMo-7B-RL"
    rows = [row(repo, "Xiaomi MiMo")]
    run = cr.rank_catalog(rows, Unlisted())
    context = rows[0].catalog_facts["benchmarks"]["context"]
    assert context == {"single_size": False, "undated_sibling": True}
    assert f"Publisher's repositories unknown, cards read strictly: {repo}" in run.summary_lines()


def test_the_run_summary_lists_unknown_names_refused_aliases_and_ambiguities():
    rows = oracle_rows() + [
        row("Amazon-FMR/Ergo", "Amazon Ergo"),
        row("Qwen/Qwen3-30B-A3B-Instruct-2507", "Qwen"),
        row("openai/gpt-oss-20b", "gpt-oss"),
    ]
    run = cr.rank_catalog(rows, RecordedCards())
    lines = run.summary_lines()
    text = "\n".join(lines)
    assert lines[0].startswith("Ranking: 13 cards of the retained families (read 13)")
    assert "Benchmark names the vocabulary does not know, by frequency:" in text
    assert (
        "Assumed aliases refused (holes, not values): GPQA -> GPQA Diamond (3), "
        "LiveCodeBench -> LiveCodeBench v6 (3)"
    ) in text
    assert (
        "Benchmark tables where no column names the card's model: "
        "Qwen/Qwen3-30B-A3B-Instruct-2507 (1)"
    ) in text
    assert run.ambiguities == []
    assert "Cards read without a ranked value" in text and "openai/gpt-oss-20b" in text
    assert "Ranked models per family: Amazon Ergo 0, Gemma 3, IBM Granite 2" in text


def test_two_columns_naming_the_model_are_an_ambiguity_and_a_hole():
    class Ambiguous(RecordedCards):
        def readme(self, repo):
            return cr.CardFetch(
                cr.CARD_READ,
                "## Evaluation\n\n| Benchmark | Qwen3.5-9B | Qwen3.5-9B |\n|---|---|---|\n"
                "| MMLU-Pro | 80.0 | 81.0 |\n| IFEval | 90.0 | 91.0 |\n",
            )

    rows = [row("Qwen/Qwen3.5-9B", "Qwen")]
    run = cr.rank_catalog(rows, Ambiguous())
    assert rows[0].catalog_facts["benchmarks"]["values"] == {}
    ((repo, note),) = run.ambiguities
    assert repo == "Qwen/Qwen3.5-9B" and "ambiguous, 2 columns name the model" in note
    assert "Ambiguity: Qwen/Qwen3.5-9B: table" in "\n".join(run.summary_lines())


def test_eval_results_disagreeing_with_the_table_are_reported_never_ranked():
    class WithEvalResults(RecordedCards):
        def eval_files(self, repo):
            return {
                ".eval_results/mmlu.yaml": "- dataset:\n    id: TIGER-Lab/MMLU-Pro\n  value: 99.0\n"
            }

    rows = [row("Qwen/Qwen3.5-9B", "Qwen")]
    run = cr.rank_catalog(rows, WithEvalResults())
    assert rows[0].catalog_facts["benchmarks"]["values"]["MMLU-Pro"] == 82.5
    assert run.eval_disagreements == [("Qwen/Qwen3.5-9B", "MMLU-Pro", 99.0, 82.5)]


def test_model_index_in_the_front_matter_is_read():
    card = "---\nmodel-index:\n- results:\n  - dataset: {name: MMLU-Pro}\n    metrics: [{type: acc, value: 70.5}]\n---\n# Card\n"
    assert cr.card_front_matter(card)["model-index"][0]["results"][0]["metrics"][0]["value"] == 70.5
    assert cr.card_front_matter("---\n: : bad\n  - [\n---\n") is None
    assert cr.card_front_matter("# no front matter") is None


# ---------------------------------------------------------------- the guard


CONTEXT = {"single_size": False, "undated_sibling": False}


def facts(repo, family, values, sha="s", ranked=True):
    return {
        "base_repo": repo,
        "family": family,
        "kind": "general",
        "benchmarks": {"card_sha256": sha, "context": dict(CONTEXT), "values": values},
        "ranking": {"position": 1, "rating": 1000, "points": 0, "rounds": 0} if ranked else None,
    }


def codes(verdict):
    return [r.code for r in verdict.reasons]


def catalog(n, family="Qwen", values=None, sha="s"):
    return [
        facts(f"org/m{i}", family, dict(values or {"MMLU-Pro": 50.0 + i}), sha=sha)
        for i in range(n)
    ]


def test_the_first_run_has_nothing_to_compare_with():
    verdict = cr.guard([{"base_repo": "org/m", "family": "Qwen", "kind": "general"}], catalog(3))
    assert not verdict.blocked and verdict.notes == ["no previous ranking to compare with"]


def test_an_unchanged_card_must_give_the_same_values():
    previous = catalog(10)
    same = cr.guard(previous, catalog(10))
    assert not same.blocked and same.reasons == []
    changed = catalog(10)
    changed[0]["benchmarks"]["values"]["MMLU-Pro"] = 1.0
    verdict = cr.guard(previous, changed)
    assert verdict.blocked
    assert verdict.reasons == [
        ("card-values", "org/m0: unchanged card, MMLU-Pro reads 1 instead of 50")
    ]
    lost = catalog(10)
    lost[0]["benchmarks"]["values"] = {"IFEval": 1.0}
    assert cr.guard(previous, lost).reasons == [
        ("card-values", "org/m0: unchanged card, MMLU-Pro is no longer read")
    ]


def test_a_value_gained_by_an_unchanged_card_is_noted_never_blocking():
    previous = catalog(10)
    grown = catalog(10)
    grown[0]["benchmarks"]["values"]["IFEval"] = 80.0
    verdict = cr.guard(previous, grown)
    assert not verdict.blocked
    assert verdict.notes == ["org/m0: unchanged card, now also reads IFEval"]


def test_a_changed_card_may_change_its_values():
    previous = catalog(10)
    current = catalog(10)
    current[0]["benchmarks"].update(card_sha256="new", values={"MMLU-Pro": 1.0})
    assert not cr.guard(previous, current).blocked


def test_an_unchanged_card_read_with_another_publisher_context_may_change():
    """The publisher released a sibling: the same card then reads differently, by design."""
    previous, current = catalog(10), catalog(10)
    current[0]["benchmarks"]["context"]["undated_sibling"] = True
    current[0]["benchmarks"]["values"]["MMLU-Pro"] = 1.0
    verdict = cr.guard(previous, current)
    assert not verdict.blocked
    assert verdict.notes == [
        "org/m0: unchanged card, another publisher context, MMLU-Pro reads 1 instead of 50"
    ]


def test_the_ranked_values_may_not_fall_below_ninety_percent():
    values = {f"b{i}": float(i) for i in range(10)}
    previous = catalog(10, values=values, sha="old")
    kept_nine = catalog(10, values={f"b{i}": float(i) for i in range(9)}, sha="new")
    assert not cr.guard(previous, kept_nine).blocked  # exactly 90 %
    kept_eight = catalog(10, values={f"b{i}": float(i) for i in range(8)}, sha="new")
    verdict = cr.guard(previous, kept_eight)
    assert verdict.blocked and verdict.reasons == [
        (
            "ranked-values",
            "the ranked values of the 10 models still in the catalog fell from 100 to 80 "
            "(floor 90%)",
        )
    ]


@pytest.mark.parametrize(
    "before, after, blocked",
    [
        (40, 37, False),  # 3 lost: within 10 % and 3
        (40, 36, True),  # 4 lost: more than 3
        (10, 9, False),  # 1 lost: exactly 10 %
        (10, 8, True),  # 2 lost: more than 10 %
    ],
)
def test_the_ranked_models_may_not_fall_by_more_than_ten_percent_or_three(before, after, blocked):
    previous = catalog(before, sha="old")
    current = catalog(before, sha="new")
    for f in current[after:]:
        f["ranking"] = None
    verdict = cr.guard(previous, current)
    assert ("ranked-lost" in codes(verdict)) is blocked


def test_newly_ranked_models_never_hide_the_ones_that_lost_their_rank():
    previous = catalog(40, sha="old")
    current = catalog(40, sha="new")
    for f in current[:5]:
        f["ranking"] = None
    current += [facts(f"org/new{i}", "Qwen", {"MMLU-Pro": 1.0}) for i in range(5)]
    verdict = cr.guard(previous, current)
    assert verdict.blocked
    assert any(r.text.startswith("5 of 40 ranked models lost") for r in verdict.reasons)


def test_a_few_models_leaving_the_catalog_are_its_rotation():
    previous = catalog(20)
    verdict = cr.guard(previous, catalog(16))  # exactly 20 %
    assert not verdict.blocked and verdict.reasons == []
    assert verdict.notes == ["left the catalog: org/m16, org/m17, org/m18, org/m19"]


def test_a_ranking_that_vanishes_is_not_a_rotation():
    verdict = cr.guard(catalog(20), catalog(15) + [facts("org/new", "Qwen", {"IFEval": 1.0})])
    assert codes(verdict) == ["ranked-gone"]
    assert verdict.reasons[0].text.startswith("5 of 20 ranked models left the catalog")


def test_a_model_no_longer_read_as_one_to_rank_lost_its_rank():
    """Its row is there: the reader of the names misjudged it, it did not leave."""
    current = catalog(20)
    for f in current[:4]:
        f.update(kind="coder", benchmarks=None, ranking=None)
    assert codes(cr.guard(catalog(20), current)) == ["ranked-values", "ranked-lost"]


def test_a_maintainer_lifts_the_reasons_named_and_no_other():
    current = catalog(20)[:15]
    current[0]["benchmarks"]["values"] = {}
    verdict = cr.guard(catalog(20), current)
    assert codes(verdict) == ["card-values", "ranked-gone"]
    assert verdict.lines()[0] == "Publication guard: BLOCKED"
    verdict.accept({"card-values": "the reader took a base score", "base-rows": "just in case"})
    assert verdict.blocked and [r.code for r in verdict.blocking] == ["ranked-gone"]
    lines = verdict.lines()
    assert lines[1].startswith("  accepted [card-values] org/m0: unchanged card")
    assert lines[1].endswith("(maintainer: the reader took a base score)")
    assert lines[2].startswith("  blocks [ranked-gone] 5 of 20")
    assert lines[3:] == ["  note: accepted for nothing, this run does not raise it: base-rows"]
    verdict.accept({"ranked-gone": "Qwen deleted them"})
    assert not verdict.blocked and verdict.lines()[0] == "Publication guard: passed"


def test_a_family_may_not_lose_its_last_ranked_model_while_its_cards_stay_the_same():
    previous = catalog(20, sha="s") + [facts("mistralai/x", "Mistral", {"AIME 2025": 1.0})]
    current = catalog(20, sha="s") + [
        facts("mistralai/x", "Mistral", {"AIME 2025": 1.0}, ranked=False)
    ]
    verdict = cr.guard(previous, current)
    assert verdict.blocked
    assert verdict.reasons == [
        (
            "family-mistral",
            "family Mistral has no ranked model any more, "
            "though the card of mistralai/x did not change",
        )
    ]
    current[-1]["benchmarks"]["card_sha256"] = "changed"
    verdict = cr.guard(previous, current)
    assert not verdict.blocked
    assert "family Mistral has no ranked model any more; its cards changed" in verdict.notes


# ---------------------------------------------------------------- the snapshot build


def _base_row(repo, family):
    return Llm(
        name=repo,
        local=0,
        link=repo + "-GGUF",
        type="x",
        is_base=True,
        quantized=True,
        catalog_facts={"base_repo": repo, "family": family, "kind": "general"},
    )


@pytest.fixture
def snapshot_dir(monkeypatch, tmp_path):
    (tmp_path / "src" / "database").mkdir(parents=True)
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(config, "LLM_Engine", None)
    monkeypatch.setattr(config, "get_hf_api", lambda: MagicMock(), raising=False)
    monkeypatch.setattr(cr, "HubCardSource", lambda _api: RecordedCards())
    return tmp_path / "src" / "database" / "catalog_snapshot_gguf.json"


def _build(rows):
    return patch.object(Database_Seeder, "build_fresh_catalog", return_value=(rows, []))


def test_the_snapshot_build_writes_the_ranking_into_the_base_rows(snapshot_dir):
    rows = [
        _base_row(repo, ORACLE_FAMILIES[repo.split("/")[0]]) for repo in ORACLE["repos"].values()
    ]
    with _build(rows):
        path = snap.generate_snapshot("gguf")
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    by_repo = {e["catalog_facts"]["base_repo"]: e["catalog_facts"] for e in entries}
    assert by_repo["Qwen/Qwen3.5-9B"]["ranking"]["position"] == 1
    assert by_repo["Qwen/Qwen3.5-9B"]["benchmarks"]["values"]["IFEval"] == 91.5


def test_the_snapshot_build_keeps_the_previous_snapshot_when_the_guard_blocks(snapshot_dir):
    rows = [
        _base_row(repo, ORACLE_FAMILIES[repo.split("/")[0]]) for repo in ORACLE["repos"].values()
    ]
    with _build(rows):
        snap.generate_snapshot("gguf")
    before = snapshot_dir.read_bytes()
    # The next run cannot read five of the cards: the ranked models fall from 7 to 2.
    failing = {repo: cr.CARD_FAILED for repo in list(ORACLE["repos"].values())[:5]}
    rows = [
        _base_row(repo, ORACLE_FAMILIES[repo.split("/")[0]]) for repo in ORACLE["repos"].values()
    ]
    with _build(rows), patch.object(cr, "HubCardSource", lambda _api: RecordedCards(failing)):
        with pytest.raises(snap.CatalogGuardBlocked, match="5 of 7 ranked models lost their rank"):
            snap.generate_snapshot("gguf")
    assert snapshot_dir.read_bytes() == before


def _oracle_base_rows():
    return [_base_row(r, ORACLE_FAMILIES[r.split("/")[0]]) for r in ORACLE["repos"].values()]


def test_a_blocked_build_is_written_once_every_reason_is_named(snapshot_dir, caplog):
    accepted = "; ".join(
        f"gguf/{code}: the Hub is down for good" for code in ("ranked-values", "ranked-lost")
    )
    with _build(_oracle_base_rows()):
        snap.generate_snapshot("gguf")
    failing = {repo: cr.CARD_FAILED for repo in list(ORACLE["repos"].values())[:5]}
    with (
        _build(_oracle_base_rows()),
        patch.object(cr, "HubCardSource", lambda _api: RecordedCards(failing)),
        caplog.at_level("INFO"),
    ):
        snap.main(["--format", "gguf", "--accept-regression", accepted])
    entries = json.loads(snapshot_dir.read_text(encoding="utf-8"))
    assert sum(1 for e in entries if e["catalog_facts"]["ranking"]) == 2
    assert "accepted [ranked-lost] 5 of 7 ranked models lost their rank" in caplog.text
    assert "Catalog regression accepted: ranked-lost: the Hub is down for good" in caplog.text


@pytest.mark.parametrize(
    "argv",
    [
        ["--format", "gguf", "--accept-regression"],
        *(
            ["--format", "gguf", "--accept-regression", text]
            for text in (
                " ",
                "the reader took a base score",  # names nothing
                "ranked-lost: for both formats?",
                "gguf/ranked-lost",
                "gguf/ranked-lost: ",
                "onnx/ranked-lost: why",
                "gguf/ranked-lost: why; and also this",
            )
        ),
    ],
)
def test_accepting_a_regression_names_a_format_a_code_and_why(argv):
    with patch.object(snap, "generate_snapshot") as build, pytest.raises(SystemExit):
        snap.main(argv)
    build.assert_not_called()


@pytest.mark.parametrize("content", ["[{broken", '{"not": "a list"}'])
def test_an_unreadable_previous_snapshot_blocks(snapshot_dir, content):
    snapshot_dir.write_text(content, encoding="utf-8")
    with _build(_oracle_base_rows()):
        with pytest.raises(snap.CatalogGuardBlocked, match="is unreadable"):
            snap.generate_snapshot("gguf")
        assert snapshot_dir.read_text(encoding="utf-8") == content
        snap.generate_snapshot("gguf", {"unreadable-reference": "starting over"})
    assert len(json.loads(snapshot_dir.read_text(encoding="utf-8"))) == 10


def test_ranking_only_reads_the_cards_again_and_keeps_the_rows(snapshot_dir):
    entries = [snap.llm_to_dict(r) for r in _oracle_base_rows()]
    derived = snap.llm_to_dict(Llm(name="d", local=0, link="c/d", type="x", is_base=False))
    entries.insert(3, derived)
    snapshot_dir.write_text(json.dumps(entries), encoding="utf-8")
    with patch.object(Database_Seeder, "build_fresh_catalog") as build:
        snap.main(["--format", "gguf", "--ranking-only"])
    build.assert_not_called()
    written = json.loads(snapshot_dir.read_text(encoding="utf-8"))
    assert [e["link"] for e in written] == [e["link"] for e in entries]
    assert written[3] == derived
    for old, new in zip(entries, written):
        if new["is_base"]:
            added = {k: new["catalog_facts"].pop(k) for k in ("benchmarks", "ranking")}
            assert added["benchmarks"]["values"]
        assert new == old
    # the guard holds here too
    failing = {repo: cr.CARD_FAILED for repo in list(ORACLE["repos"].values())[:5]}
    snap.main(["--format", "gguf", "--ranking-only"])
    before = snapshot_dir.read_bytes()
    with patch.object(cr, "HubCardSource", lambda _api: RecordedCards(failing)):
        with pytest.raises(snap.CatalogGuardBlocked):
            snap.main(["--format", "gguf", "--ranking-only"])
    assert snapshot_dir.read_bytes() == before


def test_a_reason_given_for_one_format_or_one_loss_lifts_nothing_else(snapshot_dir):
    with _build(_oracle_base_rows()):
        snap.generate_snapshot("gguf")
    before = snapshot_dir.read_bytes()
    failing = {repo: cr.CARD_FAILED for repo in list(ORACLE["repos"].values())[:5]}
    for accepted in ("mlx/ranked-lost: x; mlx/ranked-values: x", "gguf/ranked-values: x"):
        with (
            _build(_oracle_base_rows()),
            patch.object(cr, "HubCardSource", lambda _api: RecordedCards(failing)),
            pytest.raises(snap.CatalogGuardBlocked, match=r"\[ranked-lost\]"),
        ):
            snap.main(["--format", "gguf", "--accept-regression", accepted])
        assert snapshot_dir.read_bytes() == before


def test_a_build_cut_short_blocks_until_it_is_named(snapshot_dir):
    with _build(_oracle_base_rows()):
        snap.generate_snapshot("gguf")
    before = snapshot_dir.read_bytes()
    with _build(_oracle_base_rows()[:8]):  # two rows of ten the Hub did not give
        with pytest.raises(snap.CatalogGuardBlocked, match="base rows fell from 10 to 8"):
            snap.generate_snapshot("gguf")
        assert snapshot_dir.read_bytes() == before
        snap.generate_snapshot("gguf", {"base-rows": "the publisher deleted them"})
    assert len(json.loads(snapshot_dir.read_text(encoding="utf-8"))) == 8


def test_a_build_whose_rows_lost_their_content_blocks(snapshot_dir):
    def sized(size):
        rows = _oracle_base_rows()
        for row in rows:
            row.artifact_size_bytes = size
        return rows

    with _build(sized(5_000_000_000)):
        snap.generate_snapshot("gguf")
    with _build(sized(None)), pytest.raises(snap.CatalogGuardBlocked, match=r"\[base-size\]"):
        snap.generate_snapshot("gguf")


@pytest.mark.parametrize("fmt", ["mlx", "gguf"])
def test_the_build_takes_the_named_format_whatever_the_machine(snapshot_dir, fmt):
    """Both formats are built on the same Linux runner: no engine is detected."""
    seen = []

    def build(*_args):
        seen.append(config.LLM_Engine.FORMAT_TAG)
        return _oracle_base_rows(), []

    with (
        patch.object(Database_Seeder, "build_fresh_catalog", side_effect=build),
        patch.object(BaseEngine, "get_engine", side_effect=AssertionError("detected")),
    ):
        snap.main(["--format", fmt])
    assert seen == [fmt]
    assert snapshot_dir.with_name(f"catalog_snapshot_{fmt}.json").is_file()


def test_the_weekly_build_is_held_to_the_published_catalog(snapshot_dir, tmp_path, monkeypatch):
    """The workflow's order: the published catalog replaces the bundled one, then the build
    is held to it, though it is no worse than what the repository holds."""
    bundled = [snap.llm_to_dict(r) for r in _oracle_base_rows()]  # not ranked: blocks nothing
    snapshot_dir.write_text(json.dumps(bundled), encoding="utf-8")
    ranked_rows = _oracle_base_rows()
    cr.rank_catalog(ranked_rows, RecordedCards())
    ranked = [snap.llm_to_dict(r) for r in ranked_rows]
    built = tmp_path / "built"
    built.mkdir()
    for fmt in snap.FORMATS:
        (built / f"catalog_snapshot_{fmt}.json").write_text(json.dumps(ranked), encoding="utf-8")
        (built / f"built_at_{fmt}").write_text("1790000000", encoding="ascii")
    key = Key()
    monkeypatch.setattr(catalog_trust, "CATALOG_PUBLIC_KEYS", (key.public,))
    release = load_script("ci/catalog_release.py")
    release.pack(built, tmp_path / "packed")
    signature = key.sign((tmp_path / "packed" / "to-sign").read_bytes())
    failing = {repo: cr.CARD_FAILED for repo in list(ORACLE["repos"].values())[:5]}
    with fake_github() as github:
        api = release.release_api.ReleaseApi(REPO, api_url=github.url)
        github.runs[1] = catalog_trust.generated_at(1_790_000_000)
        release.publish(
            api, tmp_path / "packed", signature, 1, site_url=github.url, now=lambda: 1_790_000_000
        )
        load_script("dev/pull_catalog.py").pull(api, snapshot_dir.parent)
    published = snapshot_dir.read_bytes()
    with (
        _build(_oracle_base_rows()),
        patch.object(cr, "HubCardSource", lambda _api: RecordedCards(failing)),
        pytest.raises(snap.CatalogGuardBlocked, match="5 of 7 ranked models lost their rank"),
    ):
        snap.generate_snapshot("gguf")
    assert snapshot_dir.read_bytes() == published


@pytest.mark.parametrize("argv", [[], ["--ranking-only"], ["--format", "onnx"]])
def test_the_build_refuses_to_guess_the_format(argv):
    with patch.object(snap, "generate_snapshot") as build, pytest.raises(SystemExit):
        snap.main(argv)
    build.assert_not_called()


def test_the_run_summary_is_written_even_when_the_guard_blocks(snapshot_dir, tmp_path):
    summary = tmp_path / "summary.md"
    with _build(_oracle_base_rows()):
        snap.main(["--format", "gguf", "--summary", str(summary)])
    assert "Publication guard: passed" in summary.read_text(encoding="utf-8")
    failing = {repo: cr.CARD_FAILED for repo in list(ORACLE["repos"].values())[:5]}
    with (
        _build(_oracle_base_rows()),
        patch.object(cr, "HubCardSource", lambda _api: RecordedCards(failing)),
        pytest.raises(snap.CatalogGuardBlocked),
    ):
        snap.main(["--format", "gguf", "--summary", str(summary)])
    text = summary.read_text(encoding="utf-8")
    assert text.count("### Catalog ranking (gguf)") == 2  # appended, never replaced
    assert "Publication guard: BLOCKED" in text
    assert "5 of 7 ranked models lost their rank" in text


def test_a_name_read_from_a_card_cannot_leave_the_summary_s_code_block():
    lines = ["Ambiguity: a/b: ```", "</details> ~~~~ <img src=x>"]
    text = snap.summary_markdown("mlx", lines)
    fence = text.splitlines()[2]
    assert set(fence) == {"`"} and len(fence) == 4
    assert text.rstrip().endswith("\n" + fence)


# ---------------------------------------------------------------- the shipped snapshots


@pytest.mark.parametrize("fmt", ["mlx", "gguf"])
def test_the_shipped_snapshots_carry_the_ranking_of_their_base_rows(fmt):
    rows = json.loads((SNAPSHOTS / f"catalog_snapshot_{fmt}.json").read_text(encoding="utf-8"))
    base = [r["catalog_facts"] for r in rows if r.get("is_base") and r.get("catalog_facts")]
    assert base and all("benchmarks" in f and "ranking" in f for f in base)
    ranked = [f for f in base if f["ranking"]]
    assert ranked, "no ranked model"
    positions = sorted(f["ranking"]["position"] for f in ranked)
    # 1, 2, 2, 4: a position is one more than the number of stronger models
    assert positions[0] == 1
    assert all(p == positions.index(p) + 1 for p in positions)
    for f in base:
        if not cr.ranked_scope(f):
            assert f["benchmarks"] is None and f["ranking"] is None
        if f["ranking"]:
            assert cr.is_eligible(f["benchmarks"]["values"])


# ---------------------------------------------------------------- the Hub source


class _FakeHub:
    def __init__(self, tmp_path, files, fail=None):
        self.tmp_path, self.files, self.fail = tmp_path, files, fail or {}
        self.listed = []

    def hf_hub_download(self, repo_id, filename):
        if (repo_id, filename) in self.fail:
            raise self.fail[(repo_id, filename)]
        path = self.tmp_path / f"{repo_id.replace('/', '__')}__{filename.replace('/', '__')}"
        path.write_bytes(self.files[(repo_id, filename)].encode("utf-8"))
        return str(path)

    def model_info(self, repo_id):
        names = [f for (r, f) in self.files if r == repo_id]
        return SimpleNamespace(siblings=[SimpleNamespace(rfilename=n) for n in names])

    def list_models(self, **kwargs):
        self.listed.append(kwargs)
        if kwargs["author"] == "down":
            raise ConnectionError("reset")
        return [SimpleNamespace(id=i) for i in ("a/two", "a/one") if kwargs["author"] == "a"]


def _gated():
    import httpx2
    from huggingface_hub.errors import GatedRepoError

    request = httpx2.Request("GET", "https://huggingface.co")
    return GatedRepoError("gated", response=httpx2.Response(401, request=request))


def test_the_hub_source_lists_a_publisher_in_full(tmp_path):
    hub = _FakeHub(tmp_path, {})
    source = cr.HubCardSource(hub)
    assert source.publisher_repos("a") == ["a/one", "a/two"]
    assert hub.listed == [{"author": "a"}]  # no pipeline filter, no limit
    assert source.publisher_repos("empty") is None
    assert source.publisher_repos("down") is None


def test_the_cards_are_read_without_a_token(monkeypatch):
    monkeypatch.setattr(config, "HF_TOKEN", "hf_x")
    assert config.anonymous_hf_api().token is False


def test_the_hub_source_tells_a_card_read_gated_missing_or_failed(tmp_path):
    from huggingface_hub.errors import EntryNotFoundError

    hub = _FakeHub(
        tmp_path,
        {
            ("a/read", "README.md"): "| B | read |\n|---|---|\n| MMLU-Pro | 1 |\n",
            ("a/read", ".eval_results/hle.yaml"): "- dataset:\n    id: cais/hle\n  value: 5\n",
            ("a/read", "config.json"): "{}",
        },
        fail={
            ("a/gated", "README.md"): _gated(),
            ("a/none", "README.md"): EntryNotFoundError("no README"),
            ("a/down", "README.md"): ConnectionError("reset"),
        },
    )
    source = cr.HubCardSource(hub)
    assert source.readme("a/read").status == cr.CARD_READ
    assert source.readme("a/read").text.startswith("| B | read |")
    assert source.readme("a/gated").status == cr.CARD_GATED
    assert source.readme("a/none").status == cr.CARD_MISSING
    assert source.readme("a/down") == cr.CardFetch(cr.CARD_FAILED, error="ConnectionError")
    assert source.eval_files("a/read") == {
        ".eval_results/hle.yaml": "- dataset:\n    id: cais/hle\n  value: 5\n"
    }
    assert source.eval_files("a/gated") == {}
