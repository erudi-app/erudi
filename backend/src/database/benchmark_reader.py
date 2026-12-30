"""Benchmark reader: an official model card -> readings (benchmark, value, mode, shots, source).

Standard library only, and deterministic: the same card text and the same publisher
context always give the same readings. The catalog build fetches the cards
(``src.database.catalog_ranking``); this module never touches the network. Three
sources, in order of trust:

1. README tables: markdown pipe tables and HTML ``<table>`` (rowspan and colspan
   expanded);
2. ``model-index`` in the card's front matter (rare on official cards);
3. ``.eval_results/*.yaml`` in the repository: structured, but sometimes written by a
   third party, sometimes read off a chart, its evaluation mode in free-text
   ``notes``. Read as a cross-check only, never ranked (``best_values``).

The rule that prevents mis-attribution: **a value belongs only to the card's own
model**, through the column (or, in a transposed table, the row) whose header
*identifies* that model: same family, same generation, same size, tier and lineup, no
conflicting variant or date. A header that names another family or generation, another
size, a base checkpoint, or a word the reader does not know is a foreign model and is
never read. A header that names no family ("8B Dense", "H Small MoE") is accepted only
when the table names no other family and its distinguishing words equal the subject's.
A header that names the family and generation but no size ("Muse Glimmer 1.5") is
accepted only when that generation has a single size among the publisher's repos.

Everything else (an image, a multi-value cell, a with-tools row, two different values
for one benchmark, an unversioned name the vocabulary only assumes) is a hole, never a
guess.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field, replace
from html.parser import HTMLParser
from typing import Iterable

from src.database.benchmark_vocab import ALIAS, DATASET_IDS, KIND_OF, NEEDS_TOOLS

# =========================================================================== cleaning

_FRONT = re.compile(r"\A---\n.*?\n---\n", re.S)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_FENCE = re.compile(r"^(```|~~~).*?^\1", re.S | re.M)


def clean_card(md: str) -> str:
    md = md.replace("\r\n", "\n")
    md = _FRONT.sub("", md)
    md = _COMMENT.sub("", md)
    return _FENCE.sub("", md)


def cell_text(s: str) -> str:
    """Visible text of a cell. Block boundaries (div, p, br, li) become ' \u2028 ' so a cell
    holding "description<div>name</div>" can be split later; everything else is flattened."""
    # a short <sup> is a footnote mark ("85.0<sup>*</sup>", "<sup>1</sup>"); a long one is content
    s = re.sub(r"<sup>\s*[^<\s]{0,3}\s*</sup>", "", s, flags=re.I)
    s = re.sub(r"<(br|/?div|/?p|/?li)\b[^>]*>", " \u2028 ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = html.unescape(s).replace("\\", "")
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"(?<!\w)\*|\*(?!\w)", "", s)
    s = re.sub(r"[ \t\n\r\f\v]+", " ", s)
    s = re.sub(r"(\s*\u2028\s*)+", " \u2028 ", s).strip(" \u2028")
    return s


def flat(s: str) -> str:
    return s.replace(" \u2028 ", " ").replace("\u2028", " ")


# =========================================================================== tables


@dataclass
class Table:
    heading: str  # nearest heading above the table
    rows: list[list[str]]  # cell texts, spans expanded
    header_rows: int
    index: int  # line number in the cleaned card
    kind: str  # "md" | "html"
    path: tuple[str, ...] = ()  # every enclosing heading, outermost first, the nearest last
    # The text around the table, up to the next heading or table: (line, whether it is the
    # caption or the block right before or right after the table).
    notes: tuple[tuple[str, bool], ...] = ()


class _HTMLTables(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        # (first line, last line, grid, header rows, caption)
        self.tables: list[tuple[int, int, list[list[str]], int, str]] = []
        self._stack: list[dict] = []
        self._cell: list[str] | None = None
        self._attrs: dict = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            self._stack.append(
                {"rows": [], "row": None, "thead": False, "line": self.getpos()[0], "caption": ""}
            )
            return
        if not self._stack:
            return
        t = self._stack[-1]
        if tag == "thead":
            t["thead"] = True
        elif tag == "tr":
            t["row"], t["row_head"] = [], t["thead"]
        elif tag == "caption":
            self._cell = []
        elif tag in ("td", "th"):
            self._cell = []
            self._attrs = {
                "tag": tag,
                "colspan": _int(a.get("colspan")),
                "rowspan": _int(a.get("rowspan")),
            }
        elif self._cell is not None:
            self._cell.append(self.get_starttag_text() or "")

    def handle_startendtag(self, tag, attrs):
        if self._cell is not None:
            self._cell.append(self.get_starttag_text() or "")

    def handle_endtag(self, tag):
        if not self._stack:
            return
        t = self._stack[-1]
        if tag in ("td", "th") and self._cell is not None and t["row"] is not None:
            t["row"].append((cell_text("".join(self._cell)), self._attrs))
            self._cell = None
        elif tag == "caption" and self._cell is not None:
            t["caption"], self._cell = "".join(self._cell), None
        elif tag == "tr" and t["row"] is not None:
            is_head = t["row_head"] or (t["row"] and all(c[1]["tag"] == "th" for c in t["row"]))
            t["rows"].append((t["row"], is_head))
            t["row"] = None
        elif tag == "thead":
            t["thead"] = False
        elif tag == "table":
            self._stack.pop()
            grid, heads = _expand(t["rows"])
            self.tables.append((t["line"], self.getpos()[0], grid, heads, t["caption"]))
        elif self._cell is not None:
            self._cell.append(f"</{tag}>")

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)

    def handle_entityref(self, name):
        if self._cell is not None:
            self._cell.append(f"&{name};")

    def handle_charref(self, name):
        if self._cell is not None:
            self._cell.append(f"&#{name};")


def _int(v) -> int:
    try:
        return max(1, min(int(v), 64))
    except (TypeError, ValueError):
        return 1


def _expand(rows) -> tuple[list[list[str]], int]:
    grid: list[list[str]] = []
    pending: dict[int, list] = {}  # column -> [text, rows left]
    heads, leading = 0, True
    for cells, is_head in rows:
        out: list[str] = []
        col = 0
        queue = list(cells)
        while queue or col in pending:
            if col in pending:
                text, left = pending[col]
                out.append(text)
                if left <= 1:
                    del pending[col]
                else:
                    pending[col][1] = left - 1
                col += 1
                continue
            text, attrs = queue.pop(0)
            for _ in range(attrs["colspan"]):
                out.append(text)
                if attrs["rowspan"] > 1:
                    pending[col] = [text, attrs["rowspan"] - 1]
                col += 1
        grid.append(out)
        if leading and is_head:
            heads += 1
        else:
            leading = False
    return grid, heads


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$|^<h[1-6][^>]*>(.*?)</h[1-6]>", re.I)
_BOLD_LINE = re.compile(r"^\s*\*\*([^*]{2,80})\*\*\s*:?\s*$")
_MD_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _split_md_row(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") and not s.endswith("\\|") else s
    return [cell_text(c) for c in re.split(r"(?<!\\)\|", s)]


def _table_starts(lines: list[str], i: int) -> bool:
    return "<table" in lines[i].lower() or (
        "|" in lines[i] and i + 1 < len(lines) and bool(_MD_SEP.match(lines[i + 1]))
    )


def _is_heading(line: str) -> bool:
    return bool(_HEADING.match(line.strip()) or _BOLD_LINE.match(line))


def _blocks(lines: list[str]) -> list[list[str]]:
    """Paragraphs (runs of lines between blank ones) that hold text, not markup alone, as
    statements: a list item, a "<br>" part, or a sentence wrapped over several lines."""
    out: list[list[str]] = [[]]
    for line in lines:
        line = re.sub(r"^\s*>+", "", line)
        parts = [p.strip() for p in cell_text(line).split("\u2028") if p.strip()]
        if parts:
            if out[-1] and not re.match(r"\s*(?:[-*+•†‡§]|\d+[.)]|\[\d+\]|<)", line):
                out[-1][-1] += " " + parts.pop(0)
            out[-1] += parts
        elif not line.strip() and out[-1]:
            out.append([])
    return [b for b in out if b]


def _notes_around(lines: list[str], first: int, last: int) -> tuple[tuple[str, bool], ...]:
    """The text between the table (lines ``first`` to ``last``) and the headings or tables
    around it: everything after it, and the block right before it."""
    end = last + 1
    while end < len(lines) and not _is_heading(lines[end]) and not _table_starts(lines, end):
        end += 1
    start = first
    while start > 0 and not _is_heading(lines[start - 1]) and "</table" not in lines[start - 1]:
        if lines[start - 1].lstrip().startswith("|"):
            break
        start -= 1
    after, before = _blocks(lines[last + 1 : end]), _blocks(lines[start:first])
    return tuple((line, True) for line in (before[-1] if before else [])) + tuple(
        (line, i == 0) for i, block in enumerate(after) for line in block
    )


def extract_tables(md: str) -> list[Table]:
    md = clean_card(md)
    lines = md.split("\n")
    headings: list[tuple[int, int, str]] = []  # (line, level, text)
    for i, line in enumerate(lines):
        m = _HEADING.match(line.strip())
        if m:
            level = (
                len(m.group(1))
                if m.group(1)
                else int(re.match(r"<h(\d)", line.strip(), re.I).group(1))
            )
            headings.append((i, level, flat(cell_text(m.group(2) or m.group(3) or ""))))
        elif _BOLD_LINE.match(line):
            headings.append((i, 7, _BOLD_LINE.match(line).group(1).strip()))

    def heading_at(line_no: int) -> str:
        h = ""
        for ln, _lvl, text in headings:
            if ln >= line_no:
                break
            h = text
        return h

    def path_at(line_no: int) -> tuple[str, ...]:
        stack: list[tuple[int, str]] = []
        for ln, lvl, text in headings:
            if ln >= line_no:
                break
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, text))
        return tuple(t for _, t in stack)

    tables: list[Table] = []
    i = 0
    while i < len(lines) - 1:
        if "|" in lines[i] and _MD_SEP.match(lines[i + 1]):
            rows = [_split_md_row(lines[i])]
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                rows.append(_split_md_row(lines[j]))
                j += 1
            notes = _notes_around(lines, i, j - 1)
            tables.append(Table(heading_at(i), rows, 1, i, "md", path_at(i), notes))
            i = j
        else:
            i += 1
    p = _HTMLTables()
    p.feed(md)
    p.close()
    for line_no, last_line, grid, heads, caption in p.tables:
        if grid:
            notes = _notes_around(lines, line_no - 1, last_line - 1)
            if caption:
                notes = ((flat(cell_text(caption)), True), *notes)
            tables.append(
                Table(
                    heading_at(line_no - 1),
                    grid,
                    max(heads, 1),
                    line_no - 1,
                    "html",
                    path_at(line_no - 1),
                    notes,
                )
            )
    tables.sort(key=lambda t: t.index)
    return tables


# =========================================================================== model identity

FAMILIES = [  # (family id, regex); first match in this order wins (ministral before mistral)
    ("qwen", r"qwen"),
    ("gemma", r"gemma"),
    ("granite", r"granite"),
    ("ministral", r"ministral"),
    ("magistral", r"magistral"),
    ("devstral", r"devstral"),
    ("mistral", r"mistral"),
    ("deepseek", r"deepseek|(?<![a-z])ds(?=[-\s]?v\d)"),
    ("glm", r"glm"),
    ("kimi", r"kimi"),
    ("minimax", r"minimax"),
    ("nemotron", r"nemotron"),
    ("llama", r"llama"),
    ("ergo", r"(?<![a-z])ergo"),
    ("muse", r"(?<![a-z])muse"),
    ("gpt-oss", r"gpt[-\s]?oss"),
    ("hy", r"hunyuan|(?<![a-z])hy(?=[-\s]?\d)"),
    ("mimo", r"mimo"),
    # competitors seen in comparison columns
    ("gpt", r"gpt|chatgpt|(?<![a-z])o[134](?:-mini|-pro)?(?![a-z0-9])"),
    ("claude", r"claude|opus|sonnet|haiku|fable"),
    ("gemini", r"gemini"),
    ("grok", r"grok"),
    ("phi", r"(?<![a-z])phi"),
    ("olmo", r"olmo"),
    ("seed", r"seed"),
    ("step", r"(?<![a-z])step"),
    ("ling", r"(?<![a-z])(?:ling|ring)(?![a-z])"),
    ("smollm", r"smollm"),
    ("falcon", r"falcon"),
    ("exaone", r"exaone"),
    ("apriel", r"apriel"),
    ("lfm", r"lfm"),
    ("jamba", r"jamba"),
    ("command", r"command"),
    ("aya", r"(?<![a-z])aya"),
    ("nova", r"(?<![a-z])nova(?![a-z])"),
    ("hermes", r"hermes"),
    ("internlm", r"intern(?:lm|vl|[-\s]?s?\d)"),
    ("minicpm", r"minicpm"),
    ("yi", r"(?<![a-z])yi(?=[-\s]?\d)"),
    ("baichuan", r"baichuan"),
    ("longcat", r"longcat"),
    ("inkling", r"inkling"),
    ("beam", r"(?<![a-z])beam(?![a-z])"),
    ("trinity", r"trinity"),
]
_FAM_RE = [(f, re.compile(r)) for f, r in FAMILIES]
TIERS = {
    "flash",
    "pro",
    "mini",
    "nano",
    "super",
    "ultra",
    "small",
    "medium",
    "large",
    "air",
    "lite",
    "plus",
    "max",
    "turbo",
    "bolt",
    "lightning",
    "glimmer",
    "spark",
    "speciale",
    "terminus",
    "exp",
    "scout",
    "maverick",
    "behemoth",
    "micro",
    "tiny",
    "h",
}
LINEUPS = {
    "coder",
    "code",
    "vl",
    "vision",
    "omni",
    "math",
    "prover",
    "distill",
    "guard",
    "embedding",
    "linear",
    "next",
    "dev",
    "safeguard",
    "medical",
    "med",
    "audio",
    "realtime",
    "switch",
    "phone",
    "labs",
    "preview",
    # training-stage suffixes name distinct checkpoints (MiMo-7B-SFT / -RL / -RL-Zero, -MOPD)
    "rl",
    "sft",
    "zero",
    "mopd",
    "dpo",
}
THINK = {"thinking", "reasoning", "think", "reasoner"}
INSTR = {"instruct", "chat", "it", "nothink", "nonthinking", "nonthink"}
BASE = {"base", "pretrain", "pretrained", "pt"}
NEUTRAL = {
    "dense",
    "moe",
    "unified",
    "model",
    "models",
    "ours",
    "active",
    "total",
    "params",
    "parameters",
    "hf",
    "bf16",
    "new",
    "official",
    "the",
    "a",
    "an",
    "w",
    "with",
    "without",
    "no",
    "mode",
    "default",
    "version",
    "release",
    "this",
    "fast",
    "non",
    "open",
    "nvidia",
    "meta",
    "google",
    "ibm",
    "xiaomi",
    "tencent",
    "amazon",
    "moonshot",
    "moonshotai",
    "zai",
    "openai",
    "deepmind",
    "alibaba",
    "ai",
}
_SIZE = re.compile(
    r"(?<![a-z0-9.])(e?\d+(?:\.\d+)?)\s*([bmt])(?:[\s-]*a(\d+(?:\.\d+)?)b)?(?![a-z0-9])"
)
_DATE = re.compile(r"(?<![0-9.])(2[0-9](?:0[1-9]|1[0-2])|(?:0[1-9]|1[0-2])[0-3][0-9])(?![0-9])")
_EFFORT = re.compile(r"\((x?high|medium|low|minimal|max|xmax|none)\b[^)]*\)")


@dataclass(frozen=True)
class Ident:
    family: str | None = None
    version: str | None = None
    size: str | None = None
    tier: frozenset = frozenset()
    lineup: frozenset = frozenset()
    variant: str | None = None  # "think" | "instruct" | "base"
    date: str | None = None
    unknown: frozenset = frozenset()
    effort: str | None = None

    def words(self) -> frozenset:
        """What distinguishes the model once family and generation are set aside."""
        return frozenset({self.size} - {None}) | self.tier | self.lineup | self.unknown


def ident(text: str) -> Ident:
    s = flat(text).lower().replace("_", "-")
    s = re.sub(r"^[\w.-]+/", "", s)  # an org prefix
    effort = None
    em = _EFFORT.search(s)
    if em is None:
        em = re.search(r"(?<=[a-z0-9])\s+(x?high|max|low|medium|minimal)\s*$", s)
        if em and em.group(1) in TIERS:
            # "Mistral Medium", "Qwen3 Max": the model's tier. An effort follows a name that
            # already has a tier or a size ("V4-Flash Max").
            before = s[: em.start()]
            if not (_SIZE.search(before) or TIERS & set(re.split(r"[^a-z0-9]+", before))):
                em = None
    if em:
        effort = em.group(1)
        s = s[: em.start()] + " " + s[em.end() :]
    fam = ver = None
    for f, rx in _FAM_RE:
        m = rx.search(s)
        if not m:
            continue
        fam = f
        after = s[m.end() :]
        tw = re.match(
            r"[-\s]*(" + "|".join(sorted(TIERS, key=len, reverse=True)) + r")(?=[-\s]*v?\d)", after
        )
        skip = tw.end() if tw else 0
        vm = re.match(r"[-\s]*(?:v|k|m|r)?(\d+(?:\.\d+)?)", after[skip:])
        if vm and not re.match(r"[-\s]*\d+(?:\.\d+)?\s*[bmt](?![a-z])", after[skip:]):
            ver = vm.group(1).rstrip(".")
            s = s[: m.start()] + " " + (tw.group(1) if tw else "") + " " + after[skip + vm.end() :]
        else:
            s = s[: m.start()] + " " + after
        break
    if fam is None:  # a family-less header may still carry a generation ("V4-Flash", "K2.6")
        vm = re.search(r"(?<![a-z0-9.])[vk](\d+(?:\.\d+)?)(?![0-9])", s) or re.search(
            r"(?<![a-z0-9.])(\d+\.\d+)(?![0-9.]*\s*[bmtk%]\b)(?![0-9])", s
        )
        if vm:
            ver = vm.group(1)
            s = s[: vm.start()] + " " + s[vm.end() :]
    size = None
    sm = _SIZE.search(s)
    if sm:
        size = sm.group(1) + sm.group(2) + (f"-a{sm.group(3)}b" if sm.group(3) else "")
        s = s[: sm.start()] + " " + s[sm.end() :]
    date = None
    dm = _DATE.search(s)
    if dm and (fam or ver):
        date = dm.group(1)
        s = s[: dm.start()] + " " + s[dm.end() :]
    variant = (
        "instruct" if re.search(r"non[-\s]?think|no[-\s]?think|w/o think|instant", s) else None
    )
    tier, lineup, unknown = set(), set(), set()
    for w in re.split(r"[^a-z0-9+]+", s):
        if not w:
            continue
        if w in TIERS:
            tier.add(w)
        elif w in LINEUPS:
            lineup.add(w)
        elif w in THINK:
            variant = variant or "think"
        elif w in INSTR:
            variant = variant or "instruct"
        elif w in BASE:
            variant = "base"
        elif (
            w in NEUTRAL
            or w in ("thinking", "instant")
            or w.isdigit()
            or re.fullmatch(r"\d+e|\d+k|v\d+|a\d+b", w)
        ):
            continue
        else:
            unknown.add(w)
    return Ident(
        fam,
        ver,
        size,
        frozenset(tier),
        frozenset(lineup),
        variant,
        date,
        frozenset(unknown),
        effort,
    )


@dataclass(frozen=True)
class Context:
    """Facts about the subject that only the publisher's repo list (and the card title) can give."""

    # One size of this generation, tier and lineup: a size-less header is the subject.
    single_size: bool = False
    # The publisher has the same model without the subject's date suffix: a dateless header
    # names that earlier checkpoint. Assumed when the publisher's list is unknown.
    undated_sibling: bool = True
    # The card's H1 when the repository name carries a date where the version goes
    # ("Magistral-Small-2509" is "Magistral Small 1.2").
    alias: "Ident | None" = None

    def to_facts(self) -> dict[str, bool]:
        """The publisher's part: what a reading depends on besides the card's text."""
        return {"single_size": self.single_size, "undated_sibling": self.undated_sibling}


def same_model(
    header: str, subject: Ident, *, foreign_in_table: bool, ctx: Context | None = None
) -> tuple[bool, str | None]:
    """Does ``header`` designate the card's own model? Returns (match, mode)."""
    ctx = ctx or Context()
    if ctx.alias is not None:
        ok, mode = same_model(
            header,
            ctx.alias,
            foreign_in_table=foreign_in_table,
            ctx=Context(single_size=True, undated_sibling=ctx.undated_sibling),
        )
        if ok:
            return ok, mode
    single_size = ctx.single_size
    h = ident(header)
    if h.variant == "base" and subject.variant != "base":
        return False, None
    if h.variant and subject.variant and h.variant != subject.variant:
        return False, None
    if h.date and h.date != subject.date:
        return False, None  # another checkpoint of the line (an update, an earlier snapshot)
    if subject.date and not h.date and ctx.undated_sibling:
        return False, None
    if h.family is None:
        if not h.words() and not (h.version and h.version == subject.version):
            return False, None
        if h.words() != subject.words():
            return False, None
        if h.version and h.version != subject.version:
            return False, None
        # Gemma 1's "7B Params" is on the -it card and scores the pretrained checkpoint: a
        # size alone names no checkpoint when the repository name states a variant
        if subject.variant and not (h.version or h.variant or h.tier or h.lineup):
            return False, None
        # without a family or a generation, a bare "8B" is safe only where no other family appears
        if foreign_in_table and not h.version:
            return False, None
    else:
        if (
            h.unknown
            or h.family != subject.family
            or (h.version or None) != (subject.version or None)
        ):
            return False, None
        if h.tier != subject.tier or h.lineup != subject.lineup:
            return False, None
        if h.size != subject.size:
            same_total = h.size and subject.size and subject.size.startswith(h.size + "-")
            if not (same_total or (h.size is None and single_size)):
                return False, None
    mode = h.variant if h.variant and not subject.variant else None
    if h.effort:
        mode = f"{mode or ''}effort:{h.effort}"
    return True, mode


def model_like(cell: str) -> bool:
    i = ident(cell)
    return (i.family is not None and (i.version or i.size) is not None) or (
        i.size is not None and not i.unknown
    )


# =========================================================================== benchmark names and values

_MODE_OK = re.compile(
    r"^(no[-\s]?tools?|w/?o[-\s]?tools?|without tools|avg|average|average over \d+|mean|avg@\d+|mean@\d+|pass@1|"
    r"prompt|prompt[-\s,]*strict|strict|acc|accuracy|em|score|%|overall|text|text[-\s]?only|ibm|official|reported|"
    # terminus is Terminal-Bench's own agent; Aug 24 - May 25 is LiveCodeBench v6 itself
    r"agentic(?: coding)?|single attempt(?: acc)?|terminus(?:[-\s]?2)?|aug 24 ?- ?may 25|\d+[-\s]?runs?|\d+[-\s]?seeds?|cot|\d+[-\s]?shot,? ?cot|v\d+(\.\d+)?)$"
)
_MODE_TOOLS = re.compile(
    r"(?<!o)(with|w/)\s*(tools?|search|python|code|browsing|internet|ci\b)|tool[-\s]?use|\btir\b|"
    r"\bpython\b|\bsearch\b"
)
# Several runs or agents behind one score: never ranked, whatever the benchmark.
_AGGREGATED = re.compile(
    r"\bheavy\b|swarm|multi-?agent|best[- ]of|\bbest\b.*\breported\b|multiple attempts|parallel|"
    r"majority|\b(?:maj|pass)@(?!1\b)\d+"
)
_SHOTS = re.compile(r"(\d+)[-\s]?shot")
_VISION = re.compile(
    r"vision|visual|multimodal|multi-modal|image|video|audio|speech|ocr|document|chart|vqa|\bvl\b|"
    r"asr|tts|safety|preparedness",
    re.I,
)
_TEXT_OK = re.compile(r"language|text", re.I)
_BENCH_HEADING = re.compile(
    r"bench|eval|result|performance|score|capabilit|comparison|leaderboard", re.I
)
_SPEC_ROW = re.compile(
    r"param|layer|hidden|heads?\b|dimension|experts?\b|context|vocab|window|precision|"
    r"architecture|embedding size|intermediate|activation|download|size$|position",
    re.I,
)
_SPEC_READ = re.compile(r"param|^#|^size\b|^number of|\blayers?\b|hidden size|vocab", re.I)
_SPEC_HEADING = re.compile(
    r"architecture|backbone|spec|config|overview|detail|parameter|download|quantiz|deploy|"
    r"hardware|sampling|setting|encoder|links?$|summary|requirement",
    re.I,
)


def non_text(label: str) -> bool:
    """A heading or section label that announces vision / audio / safety results."""
    if re.search(r"vision[-\s]?language|\bvl\b|multimodal|multi-modal", label, re.I):
        return True
    return bool(_VISION.search(label)) and not _TEXT_OK.search(label)


_PRETRAINED = re.compile(r"\bpre-?train", re.I)


def excluded_by_path(path: tuple[str, ...], subject: Ident) -> str | None:
    """Why no table under these headings scores the card's model, or ``None``.

    Every enclosing heading counts, not the nearest alone: DeepSeek-V3 puts its base
    checkpoint's results under "Base Model > Standard Benchmarks". A non-text or a base /
    pretrained heading excludes the table. A chat or reasoning heading excludes it only
    when the repository name states the other variant (Ministral's "Reasoning" table on an
    ``-Instruct`` card): "Chat Model" on a card whose name states none is that model.
    """
    for heading in path:
        if non_text(heading):
            return f"heading {heading!r} is not text"
        variant = ident(heading).variant
        if variant == "base" or _PRETRAINED.search(heading):
            if subject.variant != "base":
                return f"heading {heading!r} names another variant"
        elif variant and subject.variant and variant != subject.variant:
            return f"heading {heading!r} names another variant"
    return None


_SECTION_MODE = re.compile(
    r"^\W*(?P<bare>(?:non|no)[-\s]?think\w*|thinking|reasoning|instruct)\W*$|"
    r"[(（]\s*(?P<paren>(?:non|no)[-\s]?think\w*|thinking|instruct)\s*[)）]|"
    r"\b(?P<mode>(?:non|no)[-\s]?think\w*|thinking|reasoning|instruct)\s+mode\b",
    re.I,
)


def section_mode_of(label: str) -> str | None:
    """The mode a section row states for the rows below it: "Non-Thinking Mode", "Knowledge &
    STEM (Thinking)". A topic ("Instruction Following", "Reasoning & Coding") states none."""
    m = _SECTION_MODE.search(label)
    if not m or (m.group("bare") or "").lower() == "reasoning":
        return None  # a bare "Reasoning" row is the topic
    word = (m.group("bare") or m.group("paren") or m.group("mode")).lower()
    return "think" if word in ("thinking", "reasoning") else "instruct"


def norm_key(name: str) -> str:
    s = name.lower().replace("τ", "tau").replace("𝜏", "tau").replace("³", "3").replace("²", "2")
    return re.sub(r"[^a-z0-9.+]", "", s).strip(".")


@dataclass
class BenchName:
    canonical: str | None
    raw: str
    mode: str | None = None  # "tools" readings are kept but never ranked
    assumed: bool = False
    strict: bool = False  # IFEval's strict prompt-level accuracy, stated as such


def is_prompt_strict(metric: str) -> bool:
    """IFEval has four accuracies (prompt or instruction level, strict or loose) and cards
    also publish their average: the strict prompt-level one is the benchmark's own."""
    return "prompt" in metric.lower() and "strict" in metric.lower()


def _resolve_one(name: str) -> BenchName:
    out = BenchName(None, name)
    low = name.lower()
    base = name
    for group in re.findall(r"\(([^)]*)\)", name):
        g = group.strip().lower()
        if _AGGREGATED.search(g):
            out.mode = "heavy"
        elif _MODE_TOOLS.search(g):
            out.mode = out.mode or "tools"
        g2 = _SHOTS.sub("", g).strip(" ,;")
        if not g2 or _MODE_OK.match(g2) or _MODE_TOOLS.search(g) or _AGGREGATED.search(g):
            # a version in parentheses stays part of the name ("BFCL (v4)")
            base = base.replace(
                f"({group})", " " + (g2 if re.fullmatch(r"v\d+(\.\d+)?", g2) else "") + " "
            )
    if re.search(r"(?<![a-z])(with|w/)\s*(tools?|search|python|ci)\b", low):
        out.mode = out.mode or "tools"
    base = re.sub(
        r"(?i)\b(no tools|w/o tools|without tools|with tools|w/ tools|with search|w/ search|with python|"
        r"w/ python|w/ cot|with cot|pass@1|avg@\d+|mean@\d+|\d+[-\s]?shot|cot)\b",
        " ",
        base,
    )
    base = re.sub(r"[*†‡§¹²³⁴⁵#↓↑]+\s*$", "", base.strip())
    key = norm_key(base)
    hit = ALIAS.get(key)
    if hit is None:
        for suffix in ("acc", "accuracy", "score", "avg", "average", "overall", "em", "pass1"):
            if key.endswith(suffix) and ALIAS.get(key[: -len(suffix)]):
                hit = ALIAS[key[: -len(suffix)]]
                break
    if hit:
        out.canonical, out.assumed = hit
        if out.canonical in NEEDS_TOOLS:
            if out.mode == "tools":
                out.mode = None  # its plain reading
            elif re.search(r"\b(?:no|without|w/o)[-\s]?tools?\b", low):
                out.mode = "without-tools"  # another measure, never ranked
        out.strict = out.canonical == "IFEval" and is_prompt_strict(low)
        if out.canonical == "IFEval" and re.search(r"\b(?:avg|average|mean|loose)\b", low):
            out.canonical, out.assumed = None, False  # another accuracy than IFEval's own
    return out


def resolve_benchmark(raw: str) -> BenchName:
    """Resolve a row label; a label glued to a description ("Agentic coding<div>SWE-bench Pro</div>")
    is tried part by part, last part first."""
    whole = _resolve_one(flat(raw))
    if whole.canonical or "\u2028" not in raw:
        return whole
    parts = [p.strip() for p in raw.split("\u2028")]
    # "BrowseComp<br>(w/ctx manage)": a part in parentheses qualifies the name beside it
    qualifiers = " ".join(p for p in parts if p.startswith("("))
    for part in reversed([p for p in parts if not p.startswith("(")]):
        r = _resolve_one(f"{part} {qualifiers}".strip())
        if r.canonical:
            r.raw = flat(raw)
            return r
    whole.raw = flat(raw)
    return whole


# ============ notes: tools provided to the model ============

_TOOL = (
    r"(?:(?:tools?|toolsets?)\b(?!\s*(?:-?\s*call|description|output|result|message))|"
    r"(?:web[- ])?(?:search|browsing|browser|click)\b|python\b|code[- ]interpreter|internet\b)"
)
# "provided all models with basic search and click tools", "equipped with ... tools",
# "using a Python tool", "agent scaffold (bash + file-edit tools)"
_PROVIDES_TOOLS = re.compile(
    r"\b(?:with|using|use[sd]?|via|access to|given|provided|equipped|employ\w*|includ\w*|allow\w*|"
    r"leverag\w*|scaffold\w*|harness)\b[^.;:]{0,60}?(?<![\w-])" + _TOOL,
    re.I,
)
_WITHOUT_TOOLS = re.compile(
    r"\b(?:without|no|w/o|not?\s+(?:use|using|given|allowed))\s+(?:any\s+|external\s+)?" + _TOOL,
    re.I,
)
_BOTH_WAYS = re.compile(r"\b(?:without and with|with and without|with or without)\b", re.I)
_QUALIFIER = re.compile(
    r"^\W*(?:with|w/|without|w/o|no)\s+(?:\w+\s+)?(?:tools?|search|python)\b\W*", re.I
)
_SERIES = re.compile(r"^\W*(?:series|suite|family)\b", re.I)
_WORD = re.compile(r"[^\s,;/()\[\]:]+")


def _named_benchmarks(sentence: str, keys: set[str]) -> tuple[set[str], bool]:
    """(keys of the benchmarks a sentence names, whether it names only a variant). A name
    followed by its own qualifier ("HLE (w/ tools)", "HLE with tools") names that row, whose
    label already says it; "the SWE-bench series" names every benchmark of that prefix."""
    words = list(_WORD.finditer(sentence))
    named: set[str] = set()
    qualified = False
    i = 0
    while i < len(words):
        for n in range(min(6, len(words) - i), 0, -1):
            key = label_key(sentence[words[i].start() : words[i + n - 1].end()])
            rest = sentence[words[i + n - 1].end() :]
            series = {k for k in keys if k.startswith(key)} if _SERIES.match(rest) else set()
            if len(key) < 3 or not (key in keys or series):
                continue
            if _QUALIFIER.match(rest):
                qualified = True
            else:
                named |= series or {key}
            i += n - 1
            break
        i += 1
    return named, qualified


_BASE_NOTE = re.compile(
    r"\b(?:base|pre-?trained(?:\s+base)?)\s+(?:models?|checkpoints?|versions?)\b", re.I
)


def scores_base_models(notes: Iterable[tuple[str, bool]]) -> bool:
    """Whether a note next to the table says it scores base models: Hunyuan-A13B-Instruct's
    card gives "several base models" one table, Gemma 1.1's its "pre-trained base models"."""
    return any(
        adjacent
        and _BASE_NOTE.search(sentence)
        and re.search(r"evaluat|benchmark|result|score|report|measur", sentence, re.I)
        for line, adjacent in notes
        for sentence in re.split(r"(?<=[.;])\s+", line)
    )


def label_key(label: str) -> str:
    """The key of a row label without its qualifiers, singular ("Search Agents")."""
    key = norm_key(re.sub(r"\([^)]*\)", "", flat(label)))
    return key[:-1] if key.endswith("s") and len(key) > 4 else key


def tools_provided(notes: Iterable[tuple[str, bool]], labels: Iterable[str]) -> set[str] | None:
    """The benchmarks or categories of the table (as ``label_key``) its notes say were run with
    tools, search or browsing; ``None`` when a note next to the table says so of the table as
    a whole.

    GLM-4-32B-0414 publishes a plain "SimpleQA" column and says under the table that every
    model was given search and click tools: another measure than SimpleQA from memory.
    """
    keys = {label_key(k) for k in ALIAS} | {label_key(label) for label in labels}
    keys = {k for k in keys if len(k) >= 3}
    out: set[str] = set()
    for line, adjacent in notes:
        # the item's own label ("- BrowseComp: ...") names what its sentences are about, a
        # benchmark the table does not hold included: never the whole table
        label = line.split(":", 1)[0] if ":" in line[:80] else ""
        topic, topic_qualified = _named_benchmarks(label, keys)
        for sentence in re.split(r"(?<=[.;])\s+", line):
            named, qualified = _named_benchmarks(sentence, keys)
            if _BOTH_WAYS.search(sentence) or _WITHOUT_TOOLS.search(sentence):
                continue  # it tells the variants apart, and the rows are labelled so
            if not _PROVIDES_TOOLS.search(sentence):
                continue
            if named or topic:
                out |= named or topic
            elif adjacent and not (label or qualified or topic_qualified):
                return None
    return out


_HOLE = re.compile(
    r"^(?:-+|—|–|n/?a|na|n\.a\.|none|null|/|x|tbd|\?|not multimodal|not supported|unsupported|)$",
    re.I,
)
_NUM = re.compile(
    r"^(-?\d+(?:[.,]\d+)?)\s*(%)?\s*(?:pts?)?\s*(?:\(\s*[-+±]\d+(?:\.\d+)?\s*%?\s*\))?\s*[*†‡§]*$"
)


@dataclass(frozen=True)
class Value:
    """The one number of a cell, and whether the cell writes it as a percentage."""

    number: float
    percent: bool = False


def parse_cell(cell: str) -> Value | None | str:
    """A ``Value``; ``None`` for a declared hole; ``"?"`` when the cell is not exactly one
    number (two values, a range, a bound or an approximation: ``<1``, ``>90``, ``~70``)."""
    s = flat(cell).replace("\u2212", "-").replace("\u00a0", " ").strip()
    s = re.sub(r"\s*±\s*\d+(?:\.\d+)?", "", s)
    # "1,659" (an Elo) groups thousands; any other comma, a leading "0," included, is a
    # decimal comma ("82,5", "0,812").
    s = re.sub(r"^(-?[1-9]\d{0,2}),(\d{3})(?!\d)", r"\1\2", s)
    if _HOLE.match(s):
        return None
    m = _NUM.match(s)
    if not m:
        return "?"
    return Value(float(m.group(1).replace(",", ".")), bool(m.group(2)))


# What a score of each kind can be. A value outside its range is another quantity under the
# benchmark's name (a percentile under "Codeforces", an Elo under "WildBench"): a hole.
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "pct": (0.0, 100.0),
    "elo": (100.0, 5000.0),
    "raw": (-100.0, 100.0),  # judge scores: WildBench goes from -100 to 100
    "lower": (0.0, float("inf")),  # read, never ranked
}


def plausible(benchmark: str | None, value: float) -> bool:
    if benchmark is None:
        return True
    low, high = PLAUSIBLE[KIND_OF[benchmark]]
    return low <= value <= high


def fraction_scale(cells: Iterable[Value]) -> bool | None:
    """Whether percentage scores are written on a 0-1 scale: ``True`` when none is above 1
    and none carries a ``%``, ``False`` when none could be a fraction, ``None`` when some
    could and others say otherwise: "0.9" beside "82.5" is a low score or a fraction."""
    cells = [c for c in cells if c.number != 0]
    small = [c for c in cells if abs(c.number) <= 1 and not c.percent]
    if not small:
        return False
    return True if len(small) == len(cells) else None


# =========================================================================== reading


@dataclass
class Reading:
    repo: str
    benchmark: str | None  # canonical; None = a name the vocabulary does not know
    value: float
    raw_name: str
    header: str
    mode: str | None = None
    assumed: bool = False
    source: str = "table"
    table: int = -1
    scaled: bool = False
    strict: bool = False


@dataclass
class CardResult:
    repo: str
    readings: list[Reading] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _is_section_row(row: list[str], name_col: int) -> bool:
    label = row[name_col].strip() or row[0].strip()
    others = [c for k, c in enumerate(row) if k != name_col and c.strip() and c.strip() != label]
    return bool(label) and not others


def _grid(t: Table) -> tuple[list[str], list[list[str]]]:
    rows = [r for r in t.rows if any(c.strip() for c in r)]
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    h = t.header_rows if t.header_rows < len(rows) else 1
    head = [
        " ".join(dict.fromkeys(rows[k][j] for k in range(h) if rows[k][j])) for j in range(width)
    ]
    return head, rows[h:]


_COLUMN_TOOLS = re.compile(
    r"\s*[(\[]?\s*(?P<how>with|w/|without|w/o|no)\s*(?:tools?|search|python)\s*[)\]]?\s*$", re.I
)


def _tool_columns(head: list[str]) -> tuple[list[str], set[int]]:
    """The headers without a trailing "(w/ tools)" or "(no tools)", and which said "with"."""
    out, with_tools = [], set()
    for j, header in enumerate(head):
        m = _COLUMN_TOOLS.search(header)
        out.append(header[: m.start()] if m and m.start() else header)
        if m and m.start() and m.group("how").lower() in ("with", "w/"):
            with_tools.add(j)
    return out, with_tools


def orient(t: Table) -> tuple[list[str], list[list[str]], bool]:
    """(column headers, body) with models across the top and benchmarks down a name column."""
    head, body = _grid(t)
    head_models = sum(1 for c in head[1:] if model_like(c))
    col_models = sum(1 for r in body if model_like(r[0]))
    head_known = sum(1 for c in head[1:] if resolve_benchmark(c).canonical)
    col_known = sum(1 for r in body if resolve_benchmark(r[0]).canonical)
    if (col_models > head_models and col_models >= 2) or (
        head_known >= 2 and head_known > col_known
    ):
        body = [r for r in body if any(c.strip() for c in r[1:])]
        grid = [head] + body
        cols = list(zip(*grid))
        return (
            [cols[0][0]] + [r[0] for r in body],
            [list(cols[j]) for j in range(1, len(cols))],
            True,
        )
    return head, body, False


def _name_column(head: list[str], body: list[list[str]]) -> int:
    """The column holding benchmark names: most resolved names among the mostly non-numeric columns."""
    best, best_score = 0, (-1, -1)
    for j in range(min(3, len(head))):
        cells = [r[j] for r in body if j < len(r) and r[j].strip()]
        if not cells or sum(1 for c in cells if isinstance(parse_cell(c), Value)) > len(cells) / 2:
            continue
        score = (sum(1 for c in cells if resolve_benchmark(c).canonical), len(set(cells)))
        if score > best_score:
            best, best_score = j, score
    return best


def read_table(t: Table, repo: str, subject: Ident, res: CardResult, *, ctx: Context) -> None:
    if len(t.rows) < 2 or max(len(r) for r in t.rows) < 2:
        return
    if t.heading and _SPEC_HEADING.search(t.heading) and not _BENCH_HEADING.search(t.heading):
        return
    head, body, transposed = orient(t)
    if not body:
        return
    nc = _name_column(head, body)
    names = [resolve_benchmark(r[nc]) for r in body]
    known = sum(1 for n in names if n.canonical)
    labels = [flat(r[nc]) for r in body if r[nc].strip()]
    spec_rows = sum(1 for lab in labels if _SPEC_ROW.search(lab))
    strong = any(
        ident(h).family == subject.family
        and ident(h).family is not None
        and same_model(h, subject, foreign_in_table=True, ctx=ctx)[0]
        for h in head[1:]
    )
    if (
        known < 2
        and not any(_BENCH_HEADING.search(h) for h in t.path)
        and not (strong and spec_rows * 3 < len(labels))
    ):
        return  # not a benchmark table (specs, sampling settings, download lists...)
    if spec_rows * 2 > len(labels):
        return
    excluded = excluded_by_path(t.path, subject)
    if excluded:
        res.notes.append(f"table {t.index}: skipped, {excluded}")
        return
    if subject.variant != "base" and scores_base_models(t.notes):
        res.notes.append(f"table {t.index}: skipped, a note says it scores base models")
        return
    head, tool_cols = _tool_columns(head)
    model_cols = [j for j in range(len(head)) if j != nc]
    foreign = False
    for j in model_cols:
        i = ident(head[j])
        if i.family and (
            i.family != subject.family or (i.version or None) != (subject.version or None)
        ):
            if not (ctx.alias and i.family == ctx.alias.family and i.version == ctx.alias.version):
                foreign = True
    # metric / shots columns between the names and the models ("Metric", "#Shots")
    qual_cols = [
        j
        for j in model_cols
        if j <= 2 and re.search(r"metric|shot|setting|mode|type", head[j], re.I)
    ]
    cols: list[tuple[int, str | None]] = []
    for j in model_cols:
        if j in qual_cols:
            continue
        ok, mode = same_model(head[j], subject, foreign_in_table=foreign, ctx=ctx)
        if ok:
            cols.append((j, mode))
    # Two columns for one mode = two checkpoints of the model ("-0813" and "(Preview)"): keep the one
    # whose date is the subject's; if that does not settle it, the table is ambiguous and read as a hole.
    # A column with tools and one without are two modes, not two checkpoints.
    by_mode: dict[tuple[str | None, bool], list[int]] = {}
    for j, mode in cols:
        by_mode.setdefault((mode, j in tool_cols), []).append(j)
    kept: list[tuple[int, str | None]] = []
    for (mode, _with_tools), js in by_mode.items():
        if len(js) > 1 and subject.date:
            js = [j for j in js if ident(head[j]).date == subject.date] or js
        if len(js) > 1:
            res.notes.append(
                f"table {t.index}: ambiguous, {len(js)} columns name the model: {[flat(head[j]) for j in js]}"
            )
            continue
        kept.append((js[0], mode))
    cols = kept
    if not cols:
        res.notes.append(
            f"table {t.index}: no column identifies the model; headers={[flat(h) for h in head]}"
        )
        return
    # the scale of the table's percentages, over every model's cells
    fractions = fraction_scale(
        cell
        for row, bn in zip(body, names)
        if bn.canonical is not None and KIND_OF[bn.canonical] == "pct"
        for k, c in enumerate(row)
        if k not in (nc, *qual_cols) and isinstance(cell := parse_cell(c), Value)
    )
    # what a note can name a row by: its label, its category (a text column), its section
    row_labels: list[set[str]] = []
    section = ""
    for r in body:
        texts = [
            c
            for k, c in enumerate(r[:3])
            if c.strip() and k not in dict(cols) and k not in qual_cols
        ]
        if _is_section_row(r, nc):
            section = r[nc] or r[0]
        elif nc > 0 and r[0].strip():
            section = r[0]  # a category column writes its name on the first row of the group
        row_labels.append({label_key(c) for c in (*texts, section) if parse_cell(c) == "?"})
    with_tools = tools_provided(t.notes, (k for keys in row_labels for k in keys))
    if with_tools is None:
        res.notes.append(f"table {t.index}: with tools, a note says so of the whole table")
    elif with_tools:
        res.notes.append(f"table {t.index}: with tools, a note names {sorted(with_tools)}")
    skip_section = False
    section_mode: str | None = None
    last_name = ""
    for row, bn, row_keys in zip(body, names, row_labels):
        if row[nc].strip():
            last_name = row[nc]
        elif qual_cols and any(row[j].strip() for j in qual_cols):
            row = list(row)
            row[nc] = (
                last_name  # a continuation row ("", "w/ tools", values) belongs to the name above
            )
            bn = resolve_benchmark(last_name)
        if _is_section_row(row, nc):
            label = flat(row[nc] or row[0])
            skip_section = non_text(label)
            # a section that states no mode belongs to the mode section above it
            section_mode = section_mode_of(label) or section_mode
            continue
        if skip_section:
            continue
        if _SPEC_READ.search(flat(row[nc])) and not bn.canonical:
            continue  # "# Params", "Size (B Parameters)": a spec row inside a results table
        if qual_cols:
            qual = " ".join(row[j] for j in qual_cols if row[j].strip())
            qual = " ".join(re.sub(r"[()]", " ", qual).split())
            if qual:
                bn = resolve_benchmark(f"{row[nc]} ({qual})")
                bn.raw = flat(row[nc])
        if bn.canonical is not None:
            row_keys = row_keys | {label_key(k) for k, v in ALIAS.items() if v[0] == bn.canonical}
        needs_tools = bn.canonical in NEEDS_TOOLS
        noted = not needs_tools and (with_tools is None or bool(with_tools & row_keys))
        is_pct = bn.canonical is not None and KIND_OF[bn.canonical] == "pct"
        for j, mode in cols:
            cell = parse_cell(row[j])
            if not isinstance(cell, Value):
                continue
            v, rescale = cell.number, False
            if is_pct and abs(v) <= 1 and v != 0 and not cell.percent:
                if not fractions:
                    res.notes.append(
                        f"table {t.index}: hole, {flat(bn.raw)} {v:g} is a fraction or a low score"
                    )
                    continue
                v, rescale = round(v * 100, 4), True
            if not plausible(bn.canonical, v):
                res.notes.append(f"table {t.index}: hole, {flat(bn.raw)} {v:g} is out of range")
                continue
            res.readings.append(
                Reading(
                    repo,
                    bn.canonical,
                    v,
                    flat(bn.raw),
                    flat(head[j]),
                    bn.mode
                    or ("tools" if noted or (j in tool_cols and not needs_tools) else None)
                    or mode
                    or (section_mode if not subject.variant else None),
                    bn.assumed,
                    "table",
                    t.index,
                    rescale,
                    bn.strict,
                )
            )


def read_eval_results(repo: str, files: dict[str, str]) -> list[Reading]:
    """``.eval_results/*.yaml``: a list of {dataset: {id, task_id}, value, source, notes}."""
    out: list[Reading] = []
    for fname, text in files.items():
        for block in re.split(r"\n(?=- dataset:)", "\n" + text):
            dm = re.search(r"\bid:\s*['\"]?([^\s'\"]+)", block)
            vm = re.search(r"^\s*value:\s*['\"]?(-?\d+(?:\.\d+)?)", block, re.M)
            if not dm or not vm:
                continue
            ds = dm.group(1).lower()
            tm = re.search(r"task_id:\s*['\"]?([^\s'\"]+)", block)
            task = tm.group(1).lower() if tm else ""
            nm = re.search(r"notes:\s*(.*)", block)
            notes = nm.group(1).lower() if nm else ""
            canon = DATASET_IDS.get(ds)
            if ds == "idavidrein/gpqa" and task not in ("diamond", "gpqa_diamond"):
                canon = None
            mode = None
            if _MODE_TOOLS.search(notes) or "with_tools" in fname or "tools" in task:
                mode = "tools"
            comments = " ".join(re.findall(r"#.*", text)).lower()
            if re.search(r"graph|chart|figure|image", notes + " " + comments):
                mode = (mode + "+" if mode else "") + "from-image"
            out.append(
                Reading(
                    repo,
                    canon,
                    float(vm.group(1)),
                    f"{ds}:{task}",
                    fname,
                    mode,
                    False,
                    "eval_results",
                )
            )
    return out


def read_model_index(
    repo: str, card_data: dict | None, subject: Ident, res: CardResult, *, ctx: Context
) -> None:
    """The entries of the front matter's ``model-index`` whose ``name`` is the card's model
    (a fine-tune's card may keep its base's entry; an unnamed entry says nothing)."""
    for entry in (card_data or {}).get("model-index") or []:
        name = entry.get("name") if isinstance(entry, dict) else None
        if (
            not isinstance(name, str)
            or not same_model(name, subject, foreign_in_table=True, ctx=ctx)[0]
        ):
            res.notes.append(f"model-index: skipped, entry {name!r} does not name the model")
            continue
        read: list[tuple[str, str, BenchName, Value]] = []
        for result in entry.get("results") or []:
            dataset = result.get("dataset") or {}
            label = str(dataset.get("name") or dataset.get("type") or "")
            for metric in result.get("metrics") or []:
                value = metric.get("value")
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                kind = str(metric.get("type") or "")
                read.append((label, kind, resolve_benchmark(label), Value(float(value))))
        pct = [
            v
            for _label, _kind, bn, v in read
            if bn.canonical is not None and KIND_OF[bn.canonical] == "pct"
        ]
        # a lone value at or below 1 is a fraction or a low score: nothing beside it tells
        fractions = fraction_scale(pct) if len(pct) > 1 else None
        for label, kind, bn, value in read:
            v, rescale = value.number, False
            if bn.canonical is not None and KIND_OF[bn.canonical] == "pct" and 0 < abs(v) <= 1:
                if not fractions:
                    res.notes.append(
                        f"model-index: hole, {label} {v:g} is a fraction or a low score"
                    )
                    continue
                v, rescale = round(v * 100, 4), True
            if not plausible(bn.canonical, v):
                res.notes.append(f"model-index: hole, {label} {v:g} is out of range")
                continue
            res.readings.append(
                Reading(
                    repo,
                    bn.canonical,
                    v,
                    label,
                    kind,
                    bn.mode,
                    bn.assumed,
                    "model-index",
                    scaled=rescale,
                    strict=bn.canonical == "IFEval" and is_prompt_strict(kind),
                )
            )


def card_title(readme: str) -> str | None:
    for line in clean_card(readme or "").split("\n"):
        if line.startswith("# "):
            return flat(cell_text(line[2:]))
    return None


# A repository whose name carries one of these is a quant, a draft, a base checkpoint or an
# assistant model, never a sibling checkpoint of the subject.
_NOT_A_SIBLING = (
    "gguf",
    "mlx",
    "fp8",
    "fp4",
    "mxfp",
    "gptq",
    "awq",
    "int4",
    "int8",
    "eagle",
    "dflash",
    "-base",
    "assistant",
    "qat",
)


# Nothing known of the publisher's repositories: the strict reading.
UNKNOWN_CONTEXT = Context()


def publisher_context(repo: str, publisher_repos: Iterable[str] | None) -> Context:
    """The context of ``repo`` from the complete list of its publisher's repositories.

    ``single_size``: the publisher has one size of this generation, tier and lineup, so a
    size-less header ("Muse Glimmer 1.5") names the subject. ``undated_sibling``: the
    publisher also has the subject without its date suffix (``Qwen3-30B-A3B`` beside
    ``Qwen3-30B-A3B-Instruct-2507``), so a dateless header names that earlier checkpoint.
    A list that could not be read, or does not hold the subject, says nothing of it:
    ``UNKNOWN_CONTEXT``.
    """
    listed = set(publisher_repos or ())
    if repo not in listed:
        return UNKNOWN_CONTEXT
    me = ident(repo.split("/", 1)[1])
    sizes = {me.size}
    undated = False
    for other in listed - {repo}:
        name = other.split("/", 1)[-1]
        if any(q in name.lower() for q in _NOT_A_SIBLING):
            continue
        o = ident(name)
        if (o.family, o.version, o.tier, o.lineup) == (me.family, me.version, me.tier, me.lineup):
            sizes.add(o.size)
            if me.date and o.size == me.size and o.date != me.date and o.variant != "base":
                undated = True
    return Context(single_size=len(sizes) == 1, undated_sibling=undated)


def read_card(
    repo: str,
    readme: str,
    *,
    eval_files: dict[str, str] | None = None,
    card_data: dict | None = None,
    context: Context = UNKNOWN_CONTEXT,
) -> CardResult:
    """``context``: what the publisher's repository list says (``publisher_context``)."""
    res = CardResult(repo)
    subject = ident(repo.split("/", 1)[1])
    alias = None
    if subject.version and re.fullmatch(r"2[0-9](0[1-9]|1[0-2])", subject.version):
        # the repo name carries a release date in the version slot: the card's H1 gives the version
        title = card_title(readme)
        t_id = ident(title) if title else None
        if (
            t_id
            and t_id.family == subject.family
            and t_id.version
            and t_id.tier == subject.tier
            and not t_id.unknown
        ):
            alias = t_id
            subject = Ident(
                subject.family,
                None,
                subject.size,
                subject.tier,
                subject.lineup,
                subject.variant,
                subject.version,
                subject.unknown,
                subject.effort,
            )
    ctx = replace(context, alias=alias)
    for t in extract_tables(readme or ""):
        read_table(t, repo, subject, res, ctx=ctx)
    read_model_index(repo, card_data, subject, res, ctx=ctx)
    res.readings += read_eval_results(repo, eval_files or {})
    return res


MODE_ORDER = (None, "think", "instruct")  # plain column, else thinking, else non-thinking


# ``.eval_results`` is never ranked: on the trial corpus it carried a with-tools score filed
# as the plain benchmark (Kimi K3's HLE), values read off a chart (MiniMax-M3) and
# third-party additions. It serves as a cross-check.
RANKED_SOURCES = ("table", "model-index")


def best_values(res: CardResult, *, allow_assumed: bool = False) -> dict[str, float]:
    """One value per canonical benchmark, for the ranking: README tables first, then
    ``model-index``; within a source the plain column, else thinking, else non-thinking.
    Never a with-tools or "heavy" reading, a lower-is-better benchmark, nor an
    effort-qualified column unless the card has a single effort. Two different values for
    the same source and mode make a hole, not a pick; IFEval's strict prompt-level accuracy
    comes before any other reading of IFEval."""
    out: dict[str, float] = {}
    conflict: set[str] = set()
    efforts = {r.mode for r in res.readings if r.mode and "effort:" in r.mode}
    order = list(MODE_ORDER) + (sorted(efforts) if len(efforts) == 1 else [])
    for src in RANKED_SOURCES:
        for mode in order:
            found: dict[str, list[Reading]] = {}
            for r in res.readings:
                if r.source != src or r.benchmark is None or r.mode != mode:
                    continue
                if (r.assumed and not allow_assumed) or KIND_OF[r.benchmark] == "lower":
                    continue
                found.setdefault(r.benchmark, []).append(r)
            for b, readings in found.items():
                if b in out or b in conflict:
                    continue
                values = {r.value for r in readings if r.strict} or {r.value for r in readings}
                if len(values) == 1:
                    out[b] = values.pop()
                else:
                    conflict.add(b)
    return out
