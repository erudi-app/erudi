"""The benchmark vocabulary of the catalog ranking.

Code, not data: it names the benchmarks the ranking counts, the capability each
one measures and how official model cards spell it; it holds no score. A name the
vocabulary does not know is still read by ``benchmark_reader`` (``benchmark=None``)
and listed in the run summary, never ranked: growing the vocabulary is a reviewed
code change.

``kind``: ``"pct"`` (0-100; a row written on a 0-1 scale is rescaled), ``"elo"`` and
``"raw"`` (never rescaled), ``"lower"`` (lower is better: read, never ranked).

Aliases are matched on the *key* of a name: lowercase, the Greek tau spelled out,
superscripts folded, every character but ``[a-z0-9.+]`` removed (``"GPQA-Diamond"``
gives ``"gpqadiamond"``). An alias with a leading ``~`` is *assumed*: an unversioned
name ("GPQA", "LiveCodeBench") that a human would read as the version current cards
mean. The reading carries ``assumed=True`` and the ranking refuses it: an assumption
is a hole, never a value.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List, Tuple

# The seven capabilities, in the order a duel plays its rounds.
REASONING = "reasoning"
INSTRUCTIONS = "instructions"
MATHS = "maths"
CODE = "code"
LANGUAGES = "languages"
TOOLS = "tools"
LONG_CONTEXT = "long_context"
CAPABILITIES: Tuple[str, ...] = (
    REASONING,
    INSTRUCTIONS,
    MATHS,
    CODE,
    LANGUAGES,
    TOOLS,
    LONG_CONTEXT,
)

# canonical name -> (capability, aliases, kind)
VOCAB: Dict[str, Tuple[str, List[str], str]] = {
    # Reasoning and knowledge
    "MMLU-Pro": (REASONING, ["mmlupro"], "pct"),
    "MMLU-Redux": (REASONING, ["mmluredux"], "pct"),
    "MMLU": (REASONING, ["mmlu"], "pct"),
    "C-Eval": (REASONING, ["ceval"], "pct"),
    "SuperGPQA": (REASONING, ["supergpqa"], "pct"),
    "GPQA Diamond": (REASONING, ["gpqadiamond", "gpqad", "~gpqa"], "pct"),
    "BigBench Extra Hard": (REASONING, ["bigbenchextrahard", "bbeh"], "pct"),
    "HLE": (REASONING, ["hle", "humanitieslastexam", "humanityslastexam"], "pct"),
    "ProfBench": (REASONING, ["profbench"], "pct"),
    "SimpleQA": (REASONING, ["simpleqa"], "pct"),
    "SimpleQA Verified": (REASONING, ["simpleqaverified"], "pct"),
    "LiveBench": (REASONING, ["livebench"], "pct"),
    "ZebraLogic": (REASONING, ["zebralogic"], "pct"),
    "AGIEval": (REASONING, ["agieval"], "pct"),
    # Instruction following and chat
    "IFEval": (INSTRUCTIONS, ["ifeval"], "pct"),
    "IFBench": (INSTRUCTIONS, ["ifbench"], "pct"),
    "MultiChallenge": (INSTRUCTIONS, ["multichallenge"], "pct"),
    "Arena-Hard v2": (INSTRUCTIONS, ["arenahardv2", "arenahardv2.0", "arenahard2"], "pct"),
    "WildBench": (INSTRUCTIONS, ["wildbench"], "raw"),
    "Creative Writing v3": (INSTRUCTIONS, ["creativewritingv3"], "raw"),
    # Maths
    "HMMT Feb 25": (
        MATHS,
        ["hmmtfeb25", "hmmtfeb2025", "hmmt2025feb", "hmmt25feb", "hmmtfebruary2025"],
        "pct",
    ),
    "HMMT Nov 25": (MATHS, ["hmmtnov25", "hmmtnov2025", "hmmt2025nov", "hmmtnovember2025"], "pct"),
    "HMMT Feb 26": (MATHS, ["hmmtfeb26", "hmmtfeb2026", "hmmt2026feb", "hmmtfebruary2026"], "pct"),
    "AIME 2025": (MATHS, ["aime2025", "aime25"], "pct"),
    "AIME 2024": (MATHS, ["aime2024", "aime24"], "pct"),
    "AIME 2026": (MATHS, ["aime2026", "aime26"], "pct"),
    "MATH-500": (MATHS, ["math500"], "pct"),
    "IMO-AnswerBench": (MATHS, ["imoanswerbench"], "pct"),
    "BeyondAIME": (MATHS, ["beyondaime"], "pct"),
    # Code
    "LiveCodeBench v6": (CODE, ["livecodebenchv6", "lcbv6", "~livecodebench", "~lcb"], "pct"),
    "OJBench": (CODE, ["ojbench"], "pct"),
    "Codeforces Elo": (CODE, ["codeforceselo", "codeforcesrating", "codeforces"], "elo"),
    "SciCode": (CODE, ["scicode"], "pct"),
    "SWE-bench Verified": (CODE, ["swebenchverified", "sweverified", "swebverified"], "pct"),
    "SWE-bench Pro": (CODE, ["swebenchpro", "swepro", "swebenchpropublic"], "pct"),
    "SWE-bench Multilingual": (CODE, ["swebenchmultilingual", "swemultilingual"], "pct"),
    "Terminal-Bench 2.0": (
        CODE,
        ["terminalbench2.0", "terminalbench2", "tb2.0", "terminalbenchv2"],
        "pct",
    ),
    "Terminal-Bench 2.1": (CODE, ["terminalbench2.1"], "pct"),
    "BirdBench": (CODE, ["birdbench", "bird", "birdsql"], "pct"),
    "HumanEval": (CODE, ["humaneval"], "pct"),
    "HumanEval+": (CODE, ["humaneval+", "humanevalplus"], "pct"),
    "MBPP": (CODE, ["mbpp"], "pct"),
    "MBPP+": (CODE, ["mbpp+", "mbppplus"], "pct"),
    "Aider Polyglot": (CODE, ["aiderpolyglot", "aider"], "pct"),
    # Languages
    "MMMLU": (LANGUAGES, ["mmmlu", "multilingualmmlu"], "pct"),
    "MMLU-ProX": (LANGUAGES, ["mmluprox"], "pct"),
    "NOVA-63": (LANGUAGES, ["nova63"], "pct"),
    "INCLUDE": (LANGUAGES, ["include"], "pct"),
    "Global PIQA": (LANGUAGES, ["globalpiqa"], "pct"),
    "PolyMATH": (LANGUAGES, ["polymath"], "pct"),
    "WMT24++": (LANGUAGES, ["wmt24++", "wmt24pp"], "pct"),
    "MAXIFE": (LANGUAGES, ["maxife"], "pct"),
    "MGSM": (LANGUAGES, ["mgsm"], "pct"),
    # Tools and agents
    "BFCL v4": (TOOLS, ["bfclv4", "bfcl4"], "pct"),
    "BFCL v3": (TOOLS, ["bfclv3", "bfcl3"], "pct"),
    "Tau2-Bench": (TOOLS, ["tau2bench", "tau2", "tau2benchavg", "tau2average"], "pct"),
    "Tau3-Bench": (TOOLS, ["tau3bench", "tau3"], "pct"),
    "VITA-Bench": (TOOLS, ["vitabench"], "pct"),
    "DeepPlanning": (TOOLS, ["deepplanning"], "pct"),
    "GDPval": (TOOLS, ["gdpval", "gdpvalaa"], "elo"),
    "BrowseComp": (TOOLS, ["browsecomp"], "pct"),
    "BrowseComp-ZH": (TOOLS, ["browsecompzh"], "pct"),
    "MCP-Atlas": (TOOLS, ["mcpatlas"], "pct"),
    "Toolathlon": (TOOLS, ["toolathlon"], "pct"),
    # Long context
    "AA-LCR": (LONG_CONTEXT, ["aalcr"], "pct"),
    "LongBench v2": (LONG_CONTEXT, ["longbenchv2"], "pct"),
    "RULER 64K": (LONG_CONTEXT, ["ruler64k"], "pct"),
    "RULER 128K": (LONG_CONTEXT, ["ruler128k"], "pct"),
    "MRCR v2 128k": (
        LONG_CONTEXT,
        ["mrcrv2128k", "mrcrv28needle128k", "mrcrv28needle128kaverage"],
        "pct",
    ),
    # Read, never ranked
    "OmniDocBench 1.5": ("", ["omnidocbench1.5"], "lower"),
}

# Benchmarks that cannot be run without tools or an environment: every item hands the model
# functions to call (BFCL), a repository and its tests (SWE-bench), a terminal, simulated
# services or real MCP servers, or a web to browse. A label or a note saying tools were
# provided describes the benchmark, not an advantage, so such a reading is their plain one.
# Everywhere else (HLE, SimpleQA, GPQA, AIME...) tools change what is measured. GDPval is
# left out: its tasks can be answered with or without a harness, and cards rarely say which.
NEEDS_TOOLS: FrozenSet[str] = frozenset(
    {
        "SWE-bench Verified",
        "SWE-bench Pro",
        "SWE-bench Multilingual",
        "Terminal-Bench 2.0",
        "Terminal-Bench 2.1",
        "BFCL v3",
        "BFCL v4",
        "Tau2-Bench",
        "Tau3-Bench",
        "VITA-Bench",
        "DeepPlanning",
        "BrowseComp",
        "BrowseComp-ZH",
        "MCP-Atlas",
        "Toolathlon",
    }
)

# Hugging Face ``.eval_results`` dataset ids -> canonical name (``task_id`` refines).
DATASET_IDS: Dict[str, str] = {
    "idavidrein/gpqa": "GPQA Diamond",  # task_id must be "diamond" (the reader checks)
    "cais/hle": "HLE",
    "swe-bench/swe-bench_verified": "SWE-bench Verified",
    "scaleai/swe-bench_pro": "SWE-bench Pro",
    "tiger-lab/mmlu-pro": "MMLU-Pro",
    "livecodebench/code_generation_lite": "LiveCodeBench v6",
    "harborframework/terminal-bench-2.0": "Terminal-Bench 2.0",
    "harborframework/terminal-bench-2.1": "Terminal-Bench 2.1",
    "opencompass/aime2025": "AIME 2025",
    "math-ai/aime25": "AIME 2025",
    "math-ai/aime26": "AIME 2026",
    "matharena/aime_2026": "AIME 2026",
    "matharena/hmmt_feb_2025": "HMMT Feb 25",
    "matharena/hmmt_feb_2026": "HMMT Feb 26",
    "google/simpleqa-verified": "SimpleQA Verified",
    "openai/mmmlu": "MMMLU",
}

# key -> (canonical name, assumed)
ALIAS: Dict[str, Tuple[str, bool]] = {}
for _canon, (_cap, _aliases, _kind) in VOCAB.items():
    for _alias in _aliases:
        ALIAS[_alias.lstrip("~")] = (_canon, _alias.startswith("~"))

CAP_OF: Dict[str, str] = {name: entry[0] for name, entry in VOCAB.items()}
KIND_OF: Dict[str, str] = {name: entry[2] for name, entry in VOCAB.items()}
