"""The benchmark reader on recorded official model cards (``src.database.benchmark_reader``).

Every card under ``tests/fixtures/benchmark_cards/`` is the README the Hub served during
the 1.6.0 trial, recorded byte for byte (``.gitattributes`` keeps them so on every OS);
``publishers.json`` holds the repository ids of each publisher, the reader's publisher
context. Nothing here touches the network.

- The oracle: the 124 values a person read for the league prototype
  (``benchmark_oracle.json``) are read exactly, from the card's own column, and nothing
  else; the two assumed aliases among them are refused for the ranking.
- The gold: for every recorded card the trial checked by hand (``benchmark_gold.json``),
  every value comes from the card's own column (0 mis-attributions) and the reader reads
  as many as it did at the end of the trial.
- One recorded card per failure mode of the trial report (section 1.5), the four real
  mis-attributions the trial met among them.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from src.database.benchmark_reader import (
    PLAUSIBLE,
    UNKNOWN_CONTEXT,
    Context,
    Value,
    _is_section_row,
    _name_column,
    best_values,
    extract_tables,
    flat,
    ident,
    non_text,
    orient,
    parse_cell,
    publisher_context,
    read_card,
    resolve_benchmark,
)
from src.database.benchmark_vocab import (
    ALIAS,
    CAP_OF,
    CAPABILITIES,
    KIND_OF,
    NEEDS_TOOLS,
    VOCAB,
)

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).parent / "fixtures"
CARDS = FIXTURES / "benchmark_cards"
PUBLISHERS = json.loads((CARDS / "publishers.json").read_text(encoding="utf-8"))
ORACLE = json.loads((FIXTURES / "benchmark_oracle.json").read_text(encoding="utf-8"))
GOLD = json.loads((FIXTURES / "benchmark_gold.json").read_text(encoding="utf-8"))["cards"]


def card_text(repo: str) -> str:
    # newline="": the card as recorded, CRLF included (Qwen3.8 serves one).
    with open(CARDS / (repo.replace("/", "__", 1) + ".md"), encoding="utf-8", newline="") as f:
        return f.read()


def read(repo: str):
    context = publisher_context(repo, PUBLISHERS[repo.split("/", 1)[0]])
    return read_card(repo, card_text(repo), context=context)


def table_headers(res) -> set:
    return {r.header for r in res.readings if r.source == "table"}


# ---------------------------------------------------------------- the vocabulary


def test_every_benchmark_has_a_capability_of_the_league_and_a_known_kind():
    for name, (capability, aliases, kind) in VOCAB.items():
        assert kind in {"pct", "elo", "raw", "lower"}, name
        assert capability in CAPABILITIES or kind == "lower", name
        assert aliases, name
    assert set(CAP_OF) == set(KIND_OF) == set(VOCAB)


def test_an_alias_names_one_benchmark():
    seen = Counter(a.lstrip("~") for _c, aliases, _k in VOCAB.values() for a in aliases)
    assert [a for a, n in seen.items() if n > 1] == []
    assert len(ALIAS) == sum(seen.values())


def test_the_assumed_aliases_are_the_unversioned_names_and_marked_so():
    assumed = sorted(k for k, (_c, a) in ALIAS.items() if a)
    assert assumed == ["gpqa", "lcb", "livecodebench"]
    assert (
        resolve_benchmark("GPQA").assumed and resolve_benchmark("GPQA").canonical == "GPQA Diamond"
    )
    assert not resolve_benchmark("GPQA-Diamond").assumed
    assert resolve_benchmark("LiveCodeBench").assumed
    assert not resolve_benchmark("LiveCodeBench v6").assumed


# ---------------------------------------------------------------- values


@pytest.mark.parametrize(
    "cell, value",
    [
        ("82.5", 82.5),
        ("82.5%", 82.5),
        ("0.9%", 0.9),
        ("85.0 (+2.1)", 85.0),
        ("**85.0**<sup>*</sup>", 85.0),
        ("1,659", 1659.0),  # an Elo: the comma groups thousands
        ("82,5", 82.5),  # a decimal comma
        ("0,812", 0.812),  # one too: no number groups thousands after a leading zero
        ("\u2014", None),
        ("-", None),
        ("N/A", None),
        ("42.7 / 60.0", "?"),
        ("<1", "?"),
        (">90", "?"),
        ("~70", "?"),
        ("\u224870", "?"),
        ("70-75", "?"),
        ("70 \u2013 75", "?"),
        ("85.0 (3)", "?"),  # a rank, a run count or a second score
        ("Pass@1 20.4 Score 42.9", "?"),
        ("\u221212.5", -12.5),
    ],
)
def test_a_cell_is_one_number_a_declared_hole_or_unreadable(cell, value):
    from src.database.benchmark_reader import cell_text

    got = parse_cell(cell_text(cell))
    assert (got.number if isinstance(got, Value) else got) == value


def values_of(rows: str, models: str = "Qwen3.5-9B | GPT-5") -> dict:
    head = f"| Benchmark | {models} |\n|---|{'---|' * (models.count('|') + 1)}\n"
    return best_values(read_card("Qwen/Qwen3.5-9B", f"## Results\n\n{head}{rows}"))


def test_a_bound_is_a_hole_and_never_rescaled():
    # "<1" beside 0.5 used to read 100.0
    assert values_of("| SimpleQA | <1 | 0.5 |\n| MMLU-Pro | 0.8 | 0.7 |\n") == {"MMLU-Pro": 80.0}


def test_a_percent_sign_wins_over_the_rescale():
    # "0.9%" used to read 90.0
    assert values_of("| HLE | 0.9% | 0.4% |\n| MMLU-Pro | 80% | 70% |\n") == {
        "HLE": 0.9,
        "MMLU-Pro": 80.0,
    }


def test_a_small_score_in_a_table_of_percentages_is_a_hole():
    """0.9 beside 82.5 is a low score or a fraction: nothing in the row tells which."""
    assert values_of("| HLE | 0.9 | 0.4 |\n| MMLU-Pro | 82.5 | 70 |\n") == {"MMLU-Pro": 82.5}
    assert values_of("| HLE | 0.12 | 0.4 |\n| MMLU-Pro | 0.825 | 0.7 |\n") == {
        "HLE": 12.0,
        "MMLU-Pro": 82.5,
    }


@pytest.mark.parametrize(
    "bench, value, kept",
    [
        ("MMLU-Pro", "100", True),
        ("MMLU-Pro", "812", False),
        ("MMLU-Pro", "-3", False),
        ("Codeforces", "1,659", True),
        ("Codeforces", "51.6", False),  # a percentile under the bare name
        ("GDPval", "70.9%", False),  # a win rate, not the Elo
        ("WildBench", "-12.4", True),
        ("WildBench", "1210", False),  # its Elo, not its score
    ],
)
def test_a_value_out_of_its_kind_s_range_is_a_hole(bench, value, kept):
    values = values_of(f"| {bench} | {value} | |\n| IFEval | 80 | 70 |\n")
    assert (len(values) == 2) is kept, values


def test_every_kind_has_a_range():
    assert set(PLAUSIBLE) == {kind for _c, _a, kind in VOCAB.values()}


# ---------------------------------------------------------------- the oracle


def _oracle_readings():
    return {name: read(repo) for name, repo in ORACLE["repos"].items()}


def test_the_oracle_cards_give_every_value_read_by_hand_exactly_and_nothing_else():
    results = _oracle_readings()
    exact, wrong, missing, extra = 0, [], [], []
    for bench, per_model in ORACLE["values"].items():
        for model, want in per_model.items():
            got = best_values(results[model], allow_assumed=True).get(bench)
            if got is None:
                missing.append((model, bench))
            elif got == pytest.approx(want, abs=1e-9):
                exact += 1
            else:
                wrong.append((model, bench, want, got))
    for model, res in results.items():
        for bench in best_values(res, allow_assumed=True):
            if model not in ORACLE["values"].get(bench, {}):
                extra.append((model, bench))
    assert (exact, wrong, missing, extra) == (124, [], [], [])


def test_the_ranking_refuses_the_two_assumed_aliases_of_the_oracle_as_holes():
    results = _oracle_readings()
    holes = []
    for bench, per_model in ORACLE["values"].items():
        for model, want in per_model.items():
            got = best_values(results[model]).get(bench)
            if got is None:
                holes.append((model, bench))
            else:
                assert got == pytest.approx(want, abs=1e-9), (model, bench)
    assert sorted(holes) == sorted(
        (model, bench) for model, benches in ORACLE["assumed"].items() for bench in benches
    )
    assert len(holes) == 5 and 124 - len(holes) == 119


def test_each_oracle_model_is_read_from_its_own_column_only():
    results = _oracle_readings()
    assert table_headers(results["Qwen3.5 9B"]) == {"Qwen3.5-9B"}
    assert table_headers(results["Gemma 4 12B"]) == {"Gemma 4 12B Unified"}
    assert table_headers(results["Gemma 4 E2B"]) == {"Gemma 4 E2B"}
    assert table_headers(results["Granite 4.2 8B"]) == {"8B Dense"}
    assert table_headers(results["Ministral 3 8B"]) == {"Ministral 3 8B"}


def test_a_row_written_on_a_zero_to_one_scale_is_rescaled():
    res = _oracle_readings()["Ministral 3 8B"]
    aime = [r for r in res.readings if r.benchmark == "AIME 2025"]
    assert aime and all(r.scaled for r in aime)
    assert best_values(res)["AIME 2025"] == pytest.approx(78.7)


# ---------------------------------------------------------------- the gold


def _gold_rows(text: str, table: int, headers, excluded) -> list:
    """Rows of ``table`` with a value in a gold column (the trial's ``score60.gold_rows``)."""
    t = next(t for t in extract_tables(text) if t.index == table)
    head, body, _transposed = orient(t)
    cols = [j for j, h in enumerate(head) if flat(h) in headers]
    assert cols, (table, headers)
    nc = _name_column(head, body)
    rows, skip = [], False
    for r in body:
        if _is_section_row(r, nc):
            skip = non_text(flat(r[nc] or r[0]))
            continue
        name = flat(r[nc])
        if skip or name in excluded:
            continue
        if any(parse_cell(r[j]) is not None for j in cols):
            rows.append(name)
    return rows


@pytest.mark.parametrize("repo", sorted(GOLD))
def test_a_card_checked_by_hand_is_read_from_its_own_column_only(repo):
    gold = GOLD[repo]
    text = card_text(repo)
    res = read(repo)
    allowed = {(t["table"], h) for t in gold["tables"] for h in t["headers"]}
    misattributed = [
        (r.table, r.header, r.raw_name)
        for r in res.readings
        if r.source == "table" and (r.table, r.header) not in allowed
    ]
    assert misattributed == []
    wanted = read_count = 0
    for t in gold["tables"]:
        rows = Counter(_gold_rows(text, t["table"], t["headers"], t["excluded"]))
        got = Counter(
            r.raw_name
            for r in res.readings
            if r.source == "table" and r.table == t["table"] and r.header in t["headers"]
        )
        wanted += sum(rows.values())
        read_count += sum(min(n, got.get(name, 0)) for name, n in rows.items())
    assert (wanted, read_count) == (gold["gold"], gold["read"])


def test_the_gold_cards_yield_and_never_misattribute():
    wanted = sum(g["gold"] for g in GOLD.values())
    got = sum(g["read"] for g in GOLD.values())
    assert len(GOLD) == 23 and (wanted, got) == (367, 342)


# ---------------------------------------------------------------- failure modes (report 1.5)


def test_competitor_and_sibling_columns_are_never_read():
    # Gemma 4's table compares every size of the generation and other families.
    res = read("google/gemma-4-E4B-it")
    assert table_headers(res) == {"Gemma 4 E4B"}
    # DeepSeek writes its own model "DS-V4.1-Flash-1214" beside its siblings.
    assert table_headers(read("deepseek-ai/DeepSeek-V4.1-Flash-1214")) == {"DS-V4.1-Flash-1214"}


def test_mis_attribution_deepseek_v4_pro_preview_column_is_another_checkpoint():
    """The card of DeepSeek-V4-Pro-0813 also shows "DeepSeek-V4-Pro (Preview)": the
    dateless earlier checkpoint. Two rules refuse it: the publisher has the undated
    sibling, and of two columns naming the model the one with the subject's date wins."""
    repo = "deepseek-ai/DeepSeek-V4-Pro-0813"
    assert publisher_context(repo, PUBLISHERS["deepseek-ai"]) == Context(True, True)
    res = read(repo)
    assert table_headers(res) == {"DeepSeek-V4-Pro-0813"}
    assert best_values(res) == {"Terminal-Bench 2.1": 87.9}


def test_mis_attribution_qwen3_30b_non_thinking_column_on_the_2507_card():
    """The 2507 card's long-context table offers "Qwen3-30B-A3B (Non-Thinking)" (the April
    checkpoint) and two 2507 columns suffixed with an attention variant: the April column
    is refused (undated sibling), the variants too (an unknown word), so the table is a
    hole with a note."""
    repo = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    res = read(repo)
    assert table_headers(res) == {"Qwen3-30B-A3B-Instruct-2507"}
    assert not any("Non-Thinking" in r.header for r in res.readings)
    assert any("table 195: no column identifies the model" in n for n in res.notes)
    assert best_values(res)["MMLU-Pro"] == 78.4


def test_mis_attribution_mimo_7b_rl_and_its_dated_successor():
    """MiMo-7B-RL's card compares it with MiMo-7B-RL-0530: a dated header that is not the
    subject's date names another checkpoint."""
    res = read("XiaomiMiMo/MiMo-7B-RL")
    assert table_headers(res) == {"MiMo-7B-RL"}
    assert best_values(res)["AIME 2025"] == 55.4


@pytest.mark.parametrize(
    "repo",
    [
        "mistralai/Ministral-3-14B-Instruct-2512",
        "mistralai/Ministral-3-8B-Instruct-2512",
        "mistralai/Ministral-3-3B-Instruct-2512",
    ],
)
def test_mis_attribution_ministral_reasoning_table_on_the_instruct_cards(repo):
    """The "Reasoning" table appears verbatim on the Instruct, Base and Reasoning cards; it
    scores the Reasoning checkpoints, so an Instruct card skips it (and the Base one)."""
    res = read(repo)
    assert any("heading 'Reasoning' names another variant" in n for n in res.notes)
    assert any("heading 'Base' names another variant" in n for n in res.notes)
    values = best_values(res, allow_assumed=True)
    assert not {"AIME 2025", "AIME 2024", "GPQA Diamond", "LiveCodeBench v6"} & set(values)
    reasoning = read(repo.replace("Instruct", "Reasoning")) if "8B" in repo else None
    if reasoning is not None:
        assert best_values(reasoning)["AIME 2025"] == pytest.approx(78.7)


def test_base_checkpoint_columns_and_sections_are_never_read():
    res = read("deepseek-ai/DeepSeek-V4-Flash")
    assert not any("base" in r.header.lower() for r in res.readings)
    assert any("heading 'Base Model' names another variant" in n for n in res.notes)
    pro = read("XiaomiMiMo/MiMo-V2.5-Pro")
    assert pro.readings == [] and best_values(pro) == {}


def test_a_base_ancestor_heading_excludes_the_table_and_a_chat_one_does_not():
    """DeepSeek-V3 heads its base checkpoint's column "DeepSeek-V3" too: the table is under
    "Base Model > Standard Benchmarks", the chat model's under "Chat Model > Standard
    Benchmarks (...)". Only the second is the card's model."""
    res = read("deepseek-ai/DeepSeek-V3")
    assert any("heading 'Base Model' names another variant" in n for n in res.notes)
    assert best_values(res) == {
        "MMLU": 88.5,
        "MMLU-Redux": 89.1,
        "MMLU-Pro": 75.9,
        "IFEval": 86.1,
        "GPQA Diamond": 59.1,
        "LongBench v2": 48.7,
        "Aider Polyglot": 49.6,
        "AIME 2024": 39.2,
        "MATH-500": 90.2,
        "C-Eval": 86.5,
    }


@pytest.mark.parametrize(
    "ancestor, kept",
    [
        ("Base Model", False),
        ("Pretrained models", False),
        ("Pre-training results", False),
        ("Vision benchmarks", False),
        ("Chat Model", True),
        ("Instruct Model", True),
    ],
)
def test_every_enclosing_heading_counts(ancestor, kept):
    card = (
        f"## Results\n### {ancestor}\n#### Standard Benchmarks\n\n"
        "| Benchmark | DeepSeek-V3 | Qwen2.5 72B |\n|---|---|---|\n"
        "| MMLU | 87.1 | 85.0 |\n| HumanEval | 65.2 | 53.0 |\n"
    )
    values = best_values(read_card("deepseek-ai/DeepSeek-V3", card))
    assert values == ({"MMLU": 87.1, "HumanEval": 65.2} if kept else {})


def test_a_note_saying_the_table_scores_base_models_excludes_it():
    """Hunyuan-A13B-Instruct heads a column "Hunyuan-A13B" under "evaluated ... on several base
    models": five base scores, and nothing else of that card is readable."""
    res = read("tencent/Hunyuan-A13B-Instruct")
    assert any("a note says it scores base models" in n for n in res.notes)
    assert best_values(res) == {}


def test_a_size_alone_never_names_a_variant():
    """gemma-7b-it's card scores the pretrained model in a "7B Params" column, and says so
    nowhere; Granite's names state no variant, so its "8B Dense" is the model."""
    assert best_values(read("google/gemma-7b-it")) == {}
    assert best_values(read("ibm-granite/granite-4.2-8b"))["MMLU-Pro"] == 74.04


@pytest.mark.parametrize(
    "repo, header",
    [
        ("ibm-granite/granite-4.2-8b", "8B Dense"),
        ("ibm-granite/granite-4.0-h-small", "H Small MoE"),
        ("moonshotai/Kimi-K2-Thinking", "K2 Thinking"),
        ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", "Small 3.2 24B Instruct"),
        ("deepseek-ai/DeepSeek-V4-Flash", "V4-Flash Non-Think"),
    ],
)
def test_a_family_less_header_names_the_subject_by_its_distinguishing_words(repo, header):
    res = read(repo)
    assert header in table_headers(res)
    # Kimi's "K2 0905" (another checkpoint) is never read on the K2 Thinking card.
    assert "K2 0905" not in table_headers(res)


def test_a_marketing_version_is_read_through_the_card_title():
    """Magistral-Small-2509 puts a date where the version goes; its H1 names it
    "Magistral Small 1.2", and the card's table is read through that alias."""
    res = read("mistralai/Magistral-Small-2509")
    assert table_headers(res) == {"Magistral Small 1.2"}
    assert best_values(res) == {"AIME 2024": 86.14, "AIME 2025": 77.34, "GPQA Diamond": 70.07}


def test_modes_plain_then_thinking_then_non_thinking_and_tools_never():
    res = read("deepseek-ai/DeepSeek-V3.1")
    modes = {r.mode for r in res.readings if r.benchmark == "GPQA Diamond"}
    assert modes == {"think", "instruct"}
    thinking = {
        r.value for r in res.readings if r.benchmark == "GPQA Diamond" and r.mode == "think"
    }
    assert best_values(res)["GPQA Diamond"] in thinking
    # A with-tools row is read, never ranked.
    assert any(r.mode == "tools" for r in res.readings)


@pytest.mark.parametrize("repo, ifeval", [("Qwen/Qwen3.5-0.8B", 44.0), ("Qwen/Qwen3.5-2B", 78.6)])
def test_an_instruction_following_section_is_a_topic_not_the_instruct_mode(repo, ifeval):
    """These cards have a non-thinking section, then sections named "Instruction Following
    (Thinking)" (with a full-width closing bracket): IFEval is read in the thinking mode."""
    res = read(repo)
    assert best_values(res)["IFEval"] == ifeval
    assert {r.mode for r in res.readings if r.benchmark == "IFEval"} == {"instruct", "think"}


@pytest.mark.parametrize(
    "section, mode",
    [
        ("Instruct (Non-Thinking) Mode", "instruct"),
        ("Non-Thinking Mode", "instruct"),
        ("Knowledge & STEM (Thinking)", "think"),
        ("Reasoning mode", "think"),
        ("Instruction Following", None),
        ("Chat & Instruction Following", None),
        ("Reasoning", None),
        ("Reasoning & Coding", None),
        ("Critical Thinking", None),
    ],
)
def test_a_section_row_sets_a_mode_only_when_it_states_one(section, mode):
    card = (
        "## Results\n\n| Benchmark | Qwen3.5-9B |\n|---|---|\n"
        f"| {section} | |\n| IFEval | 80.0 |\n| MMLU-Pro | 70.0 |\n"
    )
    res = read_card("Qwen/Qwen3.5-9B", card)
    assert {r.mode for r in res.readings} == {mode}


def test_with_tools_and_heavy_rows_are_never_ranked():
    """Kimi K2 Thinking's rows go on below the benchmark: "no tools", "w/ tools", "heavy"
    (continuation rows of a Setting column): only the plain reading is ranked."""
    res = read("moonshotai/Kimi-K2-Thinking")
    hle = {r.mode: r.value for r in res.readings if r.benchmark == "HLE"}
    assert hle == {None: 23.9, "tools": 44.9, "heavy": 51.0}
    values = best_values(res)
    assert values["HLE"] == 23.9 and values["AIME 2025"] == 94.5
    # BrowseComp has no reading without tools: "w/ tools" is its plain one
    assert values["BrowseComp"] == 60.2 and values["BrowseComp-ZH"] == 62.3


def test_a_note_under_the_table_makes_a_plain_column_a_with_tools_one():
    """GLM-4-32B-0414 publishes SimpleQA 88.1 in a plain column, and says under the table that
    every model was given search and click tools for it."""
    res = read("zai-org/GLM-4-32B-0414")
    assert [(r.value, r.mode) for r in res.readings if r.benchmark == "SimpleQA"] == [
        (88.1, "tools")
    ]
    assert best_values(res) == {"IFEval": 87.6, "BFCL v3": 69.6}


def test_a_note_about_tools_changes_nothing_on_a_benchmark_that_needs_them():
    """Qwen3.6-27B documents its SWE-bench scaffold ("bash + file-edit tools"): a card that says
    nothing runs the same benchmark, so the scores compare."""
    res = read("Qwen/Qwen3.6-27B")
    assert any("with tools, a note names" in n and "swebenchverified" in n for n in res.notes)
    values = best_values(res)
    assert values["SWE-bench Verified"] == 77.2
    assert values["SWE-bench Pro"] == 53.5
    assert values["SWE-bench Multilingual"] == 71.3


def test_the_benchmarks_that_need_tools_are_never_those_answered_from_memory():
    assert NEEDS_TOOLS <= set(VOCAB)
    assert {CAP_OF[b] for b in NEEDS_TOOLS} == {"code", "tools"}
    assert not NEEDS_TOOLS & {"GDPval", "SciCode", "LiveCodeBench v6"}


@pytest.mark.parametrize(
    "label, value_kept",
    [
        ("BrowseComp (w/ tools)", True),
        ("BrowseComp with search", True),
        ("SWE-bench Verified (w/ tools)", True),
        ("Terminal-Bench 2.0 (Terminus-2)", True),
        ("BrowseComp (w/o tools)", False),
        ("BrowseComp (Agent Swarm)", False),
        ("BrowseComp (w/ ctx manage)", False),
        ("SWE-bench Verified (Multiple Attempts)", False),
        ("SWE-bench Verified (best of 8)", False),
        ("SWE-bench Verified (pass@8)", False),
        ("Terminal-Bench 2.0 (Best self-reported)", False),
        ("Tau2-Bench (heavy)", False),
        ("HLE (w/ tools)", False),
        ("AIME 2025 (w/ python)", False),
    ],
)
def test_a_tools_label_is_plain_only_on_a_benchmark_that_needs_tools(label, value_kept):
    values = values_of(f"| {label} | 60 | 50 |\n| IFEval | 80 | 70 |\n")
    assert (len(values) == 2) is value_kept, values


def test_a_with_tools_column_ranks_only_the_benchmarks_that_need_tools():
    rows = "| BrowseComp | - | 60 |\n| HLE | 20 | 45 |\n| GPQA Diamond | - | 88 |\n"
    assert values_of(rows, "Qwen3.5-9B | Qwen3.5-9B (w/ tools)") == {
        "BrowseComp": 60.0,
        "HLE": 20.0,
    }


def test_several_attempts_are_never_the_single_one():
    """Kimi K2 gives SWE-bench Verified agentless, agentic in one attempt (65.8), and agentic
    with many attempts (71.6)."""
    values = best_values(read("moonshotai/Kimi-K2-Instruct"))
    assert values["SWE-bench Verified"] == 65.8


NOTED = "| Benchmark | Qwen3.5-9B |\n|---|---|\n| HLE | 50.0 |\n| MMLU-Pro | 80.0 |\n"


@pytest.mark.parametrize(
    "before, after, kept",
    [
        ("", "> For `HLE`, models were provided with `search` tools.", {"MMLU-Pro"}),
        ("", "- HLE: evaluated using a Python tool.", {"MMLU-Pro"}),
        ("", "Some words.\n\n* HLE: run with web browsing.", {"MMLU-Pro"}),
        ("All models were equipped with a code interpreter.", "", set()),
        ("", "All scores use search tools.", set()),
        # no tools, both ways, another benchmark, a variant with its own row, tools of ours
        ("", "HLE was evaluated without tools.", {"HLE", "MMLU-Pro"}),
        ("", "We report HLE with and without tools in our report.", {"HLE", "MMLU-Pro"}),
        ("", "- OSWorld: evaluated using a browser tool.", {"HLE", "MMLU-Pro"}),
        ("", "HLE (w/ tools) used search tools.", {"HLE", "MMLU-Pro"}),
        ("", "Our model shines in long-horizon tool use.", {"HLE", "MMLU-Pro"}),
        # further down, a sentence that names no benchmark is prose
        ("", "Some words.\n\nThe app is served with Python.", {"HLE", "MMLU-Pro"}),
        ("", "## Usage\n\nCall it with search tools.", {"HLE", "MMLU-Pro"}),
    ],
)
def test_which_readings_a_note_about_tools_reaches(before, after, kept):
    card = f"## Results\n\n{before}\n\n{NOTED}\n{after}\n"
    assert set(best_values(read_card("Qwen/Qwen3.5-9B", card))) == kept


def test_a_note_may_name_a_category_of_rows():
    """DeepSeek-V3.1: "Search agents are evaluated with our internal search framework" is
    about the "Search Agent" rows, not the table: HLE without tools stays."""
    res = read("deepseek-ai/DeepSeek-V3.1")
    assert any("with tools, a note names ['searchagent']" in n for n in res.notes)
    assert {r.mode for r in res.readings if r.benchmark == "SimpleQA"} == {"tools"}
    assert best_values(res)["GPQA Diamond"] == 80.1


def test_a_sentence_wrapped_over_lines_is_one_note():
    card = f"## Results\n\n{NOTED}\nAll models were equipped with\nsearch tools.\n"
    assert best_values(read_card("Qwen/Qwen3.5-9B", card)) == {}


def test_an_html_caption_is_a_note_on_its_table():
    card = (
        "## Results\n\n<table>\n<caption>Scores with search tools</caption>\n"
        "<tr><th>Benchmark</th><th>Qwen3.5-9B</th></tr>\n"
        "<tr><td>HLE</td><td>50.0</td></tr>\n<tr><td>IFEval</td><td>80.0</td></tr>\n</table>\n"
    )
    assert best_values(read_card("Qwen/Qwen3.5-9B", card)) == {}
    assert (
        len(best_values(read_card("Qwen/Qwen3.5-9B", card.replace("with search tools", "")))) == 2
    )


def test_an_effort_column_is_ranked_only_when_it_is_the_only_one():
    # Kimi K3 publishes a single "(max)" column: ranked.
    k3 = best_values(read("moonshotai/Kimi-K3"))
    assert k3["GPQA Diamond"] == 93.5
    # DeepSeek-V4-Flash publishes "High" and "Max": neither is ranked, the plain
    # non-thinking column is.
    flash = read("deepseek-ai/DeepSeek-V4-Flash")
    assert {r.mode for r in flash.readings} >= {"effort:high", "effort:max", "instruct"}
    gpqa = {r.mode: r.value for r in flash.readings if r.benchmark == "GPQA Diamond"}
    assert best_values(flash)["GPQA Diamond"] == gpqa["instruct"]


@pytest.mark.parametrize(
    "header, tier, effort",
    [
        ("Qwen3 Max", {"max"}, None),
        ("Mistral Medium", {"medium"}, None),
        ("V4-Flash Max", {"flash"}, "max"),
        ("Qwen3.5-9B Max", set(), "max"),
        ("Kimi K3 (max)", set(), "max"),
        ("GPT-5.4 xHigh", set(), "xhigh"),
    ],
)
def test_a_trailing_effort_word_never_swallows_the_tier(header, tier, effort):
    found = ident(header)
    assert (found.tier, found.effort) == (tier, effort)


def test_ifeval_s_strict_prompt_accuracy_comes_before_its_other_metrics():
    # Granite 4.0 gives three IFEval rows: instruction strict, prompt strict, average.
    assert best_values(read("ibm-granite/granite-4.0-h-small"))["IFEval"] == 85.22
    assert values_of("| IFEval | 80 | 70 |\n| IFEval (Prompt Strict) | 75 | 60 |\n") == {
        "IFEval": 75.0
    }
    # an average is another accuracy: read under its own, unknown name
    assert values_of("| IFEval Avg | 80 | 70 |\n| MMLU-Pro | 75 | 60 |\n") == {"MMLU-Pro": 75.0}
    # two unlabelled values differ: a hole
    assert values_of("| IFEval | 80 | 70 |\n| IF-Eval | 75 | 60 |\n") == {}


def test_aime_2025_i_is_not_aime_2025():
    assert resolve_benchmark("AIME 2025").canonical == "AIME 2025"
    assert resolve_benchmark("AIME 2025-I").canonical is None


def test_a_multi_value_cell_is_a_hole():
    res = read("moonshotai/Kimi-K3")
    assert "43.5 / 56.0" in card_text("moonshotai/Kimi-K3")
    assert not any(r.raw_name.startswith("HLE") for r in res.readings)
    assert "HLE" not in best_values(res)  # "43.5 / 56.0": without and with tools


def test_glued_label_cells_and_a_crlf_card_are_read():
    """Qwen3.8's card is served with CRLF line ends and glues a description and the
    benchmark name in one cell ("Agentic coding<div>SWE-bench Pro</div>")."""
    assert "\r\n" in card_text("Qwen/Qwen3.8-27B")
    values = best_values(read("Qwen/Qwen3.8-27B"))
    assert values["SWE-bench Pro"] == 61.7 and values["GPQA Diamond"] == 89.2


def test_a_text_only_section_skips_vision_tables():
    res = read("Qwen/Qwen3.5-9B")
    assert any("heading 'Vision Language' is not text" in n for n in res.notes)


def test_results_published_as_images_read_nothing():
    res = read("openai/gpt-oss-20b")
    assert res.readings == [] and best_values(res) == {}


def test_names_the_vocabulary_lacks_are_read_and_never_ranked():
    """Amazon Ergo's card reports frontier agentic benchmarks the vocabulary does not know
    yet: the readings carry no benchmark, and the ranking has nothing of it."""
    res = read("Amazon-FMR/Ergo")
    unknown = [r for r in res.readings if r.benchmark is None]
    assert len(unknown) >= 10 and best_values(res) == {}


def test_a_card_that_could_not_be_read_gives_nothing():
    res = read_card("meta-llama/Llama-3.3-70B-Instruct", "")
    assert res.readings == [] and best_values(res) == {}


# ---------------------------------------------------------------- other sources


def index_entry(name, *results) -> dict:
    """A ``model-index`` entry: (dataset, metric type, value)."""
    return {
        "name": name,
        "results": [
            {"dataset": {"name": d}, "metrics": [{"type": k, "value": v}]} for d, k, v in results
        ],
    }


def read_index(*entries, repo="Qwen/Qwen3.5-9B"):
    return read_card(repo, "", card_data={"model-index": list(entries)})


def test_model_index_is_ranked_and_eval_results_never():
    entry = index_entry("Qwen3.5-9B", ("MMLU-Pro", "acc", 70.1), ("GPQA", "acc", 40.0))
    eval_files = {".eval_results/hle.yaml": "- dataset:\n    id: cais/hle\n  value: 56.0\n"}
    res = read_card(
        "Qwen/Qwen3.5-9B", "", card_data={"model-index": [entry]}, eval_files=eval_files
    )
    assert {(r.source, r.benchmark) for r in res.readings} == {
        ("model-index", "MMLU-Pro"),
        ("model-index", "GPQA Diamond"),
        ("eval_results", "HLE"),
    }
    # GPQA is an assumed alias (refused); HLE comes from .eval_results only.
    assert best_values(res) == {"MMLU-Pro": 70.1}


@pytest.mark.parametrize(
    "name, kept",
    [
        ("Qwen3.5-9B", True),
        ("Qwen/Qwen3.5-9B", True),
        ("Llama-3.1-405B", False),
        ("Qwen3.5-4B", False),
        ("Qwen3.5-9B-Base", False),
        ("", False),
        (None, False),
    ],
)
def test_a_model_index_entry_is_read_only_under_the_card_s_own_name(name, kept):
    res = read_index(index_entry(name, ("IFEval", "acc", 88.6)))
    assert best_values(res) == ({"IFEval": 88.6} if kept else {})


def test_model_index_fractions_are_rescaled_or_refused_when_ambiguous():
    entry = index_entry("Qwen3.5-9B", ("MMLU-Pro", "acc", 0.701), ("IFEval", "acc", 0.88))
    assert best_values(read_index(entry)) == {"MMLU-Pro": 70.1, "IFEval": 88.0}
    # a lone value at or below 1, or one beside percentages, may be a low score
    assert best_values(read_index(index_entry("Qwen3.5-9B", ("HLE", "acc", 0.7)))) == {}
    mixed = index_entry("Qwen3.5-9B", ("HLE", "acc", 0.7), ("IFEval", "acc", 88.0))
    assert best_values(read_index(mixed)) == {"IFEval": 88.0}
    huge = index_entry("Qwen3.5-9B", ("MMLU-Pro", "acc", 7010), ("IFEval", "acc", 88.0))
    assert best_values(read_index(huge)) == {"IFEval": 88.0}


def test_two_values_for_one_benchmark_and_mode_are_a_hole_not_a_pick():
    card = (
        "## Evaluation\n\n| Benchmark | Qwen3.5-9B |\n|---|---|\n| MMLU-Pro | 80.0 |\n\n"
        "## More results\n\n| Benchmark | Qwen3.5-9B |\n|---|---|\n| MMLU-Pro | 81.0 |\n"
        "| IFEval | 90.0 |\n"
    )
    assert best_values(read_card("Qwen/Qwen3.5-9B", card)) == {"IFEval": 90.0}


# ---------------------------------------------------------------- publisher context


def test_publisher_context_single_size_and_undated_sibling():
    dated = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    assert publisher_context(dated, PUBLISHERS["Qwen"]) == Context(False, True)
    assert publisher_context("XiaomiMiMo/MiMo-7B-RL", PUBLISHERS["XiaomiMiMo"]) == Context(
        True, False
    )
    # Quants and base checkpoints are not siblings.
    assert publisher_context(
        dated, [dated, "Qwen/Qwen3-30B-A3B-GGUF", "Qwen/Qwen3-30B-A3B-Base"]
    ) == Context(True, False)


@pytest.mark.parametrize("listing", [None, [], ["Qwen/Qwen3.5-4B"]])
def test_a_listing_without_the_subject_is_unknown_and_unknown_is_strict(listing):
    """A list that failed, or that holds a sibling and not the subject, assumes no single
    size and every undated sibling."""
    assert publisher_context("Qwen/Qwen3.5-9B", listing) is UNKNOWN_CONTEXT
    assert UNKNOWN_CONTEXT == Context(single_size=False, undated_sibling=True)
    card = "## Results\n\n| Benchmark | Qwen3.5 |\n|---|---|\n| IFEval | 80 |\n| HLE | 9 |\n"
    assert best_values(read_card("Qwen/Qwen3.5-9B", card)) == {}
    alone = publisher_context("Qwen/Qwen3.5-9B", ["Qwen/Qwen3.5-9B"])
    assert best_values(read_card("Qwen/Qwen3.5-9B", card, context=alone)) != {}


def test_an_unknown_context_never_reads_a_dateless_column_as_a_dated_model():
    repo = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    headers = table_headers(read_card(repo, card_text(repo)))
    assert headers == {"Qwen3-30B-A3B-Instruct-2507"}


def test_the_same_card_always_gives_the_same_readings():
    a, b = read("moonshotai/Kimi-K3"), read("moonshotai/Kimi-K3")
    assert a == b
