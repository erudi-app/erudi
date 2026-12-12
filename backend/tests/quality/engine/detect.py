"""Detectors over answer text: language (R7), loops (R6), broken encoding (R8).

All three are deliberately simple and conservative: each says "unknown" or
"nothing found" rather than guess, because a false red on a gate costs more
than a defect seen one run later.
"""

from __future__ import annotations

import re
import unicodedata

# -- language -----------------------------------------------------------------

# Frequent function words per language. Overlaps (`de`, `la`, `que`, `e`) are
# fine: the distinctive words decide.
STOPWORDS = {
    "en": set(
        "the and is are was were of to in that it for with as on this be by you not or have "
        "has from which an a can will they there their what your at been would these also but "
        "its if we us our he she do does than then so into about".split()
    ),
    "fr": set(
        "le la les des est et un une du de dans que qui pour pas sur ce cette ces sont avec "
        "plus par il elle nous vous ils elles au aux mais ou où être été fait comme son sa ses "
        "leur leurs je à très aussi peut l d qu c j n s y en ne se on était avoir tout bien "
        "voici".split()
    ),
    "es": set(
        "el la los las del es y un una unos en que por para con no se su sus al lo como más "
        "pero este esta estos son está están también muy hay ser fue ha sobre entre cuando "
        "todo puede sin porque de tiene".split()
    ),
    "de": set(
        "der die das und ist nicht ein eine einer eines einem einen zu den mit von sich des auf "
        "für im dem auch es an werden wird aus er sie wir ich sind oder bei nach wie noch kann "
        "muss dass uns hat haben war nur über".split()
    ),
    "it": set(
        "il lo gli la le della delle dei degli di del che è e un una uno per non con sono si al "
        "alla nel nella come più anche ma questo questa ha hanno essere molto può se deve da ci "
        "sul tra".split()
    ),
    "pt": set(
        "o os a as da do das dos é e um uma em que não para com por se mais mas como são foi "
        "também muito ao aos na no nas nos você ser está pode tem isso este esta ou".split()
    ),
}

# Every language `detect_language` can name: the only valid `lang` of a step or of R7.
LANGUAGES = frozenset(STOPWORDS) | {"zh", "ja", "ko"}

MIN_WORDS = 5  # below this, too little text to name a language
MIN_SHARE = 0.15  # the winner's share of function words
MIN_CJK_CHARS = 4
CJK_SHARE = 0.3  # share of CJK characters among letters that makes a text CJK

_FENCED = re.compile(r"```.*?(?:```|\Z)", re.S)
_INLINE = re.compile(r"`[^`\n]*`")
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.I)
_WORD = re.compile(r"[^\W\d_]+")


def prose(text: str) -> str:
    """The text without code blocks, inline code and links: they do not vote."""
    return _URL.sub(" ", _INLINE.sub(" ", _FENCED.sub(" ", text)))


def _script_counts(text: str) -> tuple[int, int, int, int]:
    han = kana = hangul = letters = 0
    for ch in text:
        if not ch.isalpha():
            continue
        letters += 1
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
            han += 1
        elif 0x3040 <= code <= 0x30FF:
            kana += 1
        elif 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
            hangul += 1
    return han, kana, hangul, letters


def _is_cjk(text: str) -> bool:
    han, kana, hangul, letters = _script_counts(text)
    cjk = han + kana + hangul
    return cjk >= MIN_CJK_CHARS and cjk >= CJK_SHARE * letters


def detect_language(text: str) -> str | None:
    """ISO 639-1 code of the text's language, or None when it cannot tell.

    CJK scripts are told apart by their characters (kana: `ja`, hangul: `ko`,
    otherwise `zh`); `en`, `fr`, `es`, `de`, `it` and `pt` by their function
    words. None below `MIN_WORDS` words, below `MIN_SHARE`, or on a tie.
    """
    body = prose(text)
    if _is_cjk(body):
        han, kana, hangul, _ = _script_counts(body)
        if hangul > han + kana:
            return "ko"
        if kana >= 0.1 * (han + kana):
            return "ja"
        return "zh"
    words = _WORD.findall(body.lower())
    if len(words) < MIN_WORDS:
        return None
    shares = sorted(
        ((sum(w in vocab for w in words) / len(words), lang) for lang, vocab in STOPWORDS.items()),
        reverse=True,
    )
    (best, lang), (second, _) = shares[0], shares[1]
    if best < MIN_SHARE or best == second:
        return None
    return lang


# -- loops --------------------------------------------------------------------

LOOP_MIN_REPEATS = 3  # the unit appears at least this many times back to back
LOOP_MIN_SPAN_WORDS = 15  # and the repetition covers at least this many words
LOOP_MIN_SPAN_CHARS = 30  # (CJK text, counted in characters)
LOOP_MAX_UNIT = 100  # longest unit searched, in words or characters


def loop_tokens(text: str) -> tuple[list[str], str, int]:
    """Words (or characters for CJK text), the joiner and the minimum span."""
    if _is_cjk(text):
        return [ch for ch in text if ch.isalnum()], "", LOOP_MIN_SPAN_CHARS
    return re.findall(r"\w+", text.lower()), " ", LOOP_MIN_SPAN_WORDS


def find_loop(text: str) -> str | None:
    """The repeated unit when the text loops, else None.

    A loop is a unit of 1 to `LOOP_MAX_UNIT` tokens repeated at least
    `LOOP_MIN_REPEATS` times back to back over at least the minimum span: what
    a small model emits when it degenerates until its token budget runs out.
    Code blocks, inline code and links are left out: repeated code lines are
    code, not a loop.
    """
    tokens, joiner, span = loop_tokens(prose(text))
    n = len(tokens)
    for period in range(1, min(LOOP_MAX_UNIT, n // LOOP_MIN_REPEATS) + 1):
        run = 0
        for j in range(n - period):
            if tokens[j] != tokens[j + period]:
                run = 0
                continue
            run += 1
            if run >= period * (LOOP_MIN_REPEATS - 1) and run + period >= span:
                start = j - run + 1
                return joiner.join(tokens[start : start + period])
    return None


# -- encoding -----------------------------------------------------------------

# UTF-8 read as cp1252/latin-1: `é` -> `Ã©`, `’` -> `â€™`, nbsp -> `Â\xa0`.
_CP1252_HIGH = bytes(range(0x80, 0xA0)).decode("cp1252", errors="ignore")
_CONTINUATION = "[\u0080-¿" + re.escape(_CP1252_HIGH) + "]"
_MOJIBAKE = re.compile("[ÂÃ]" + _CONTINUATION + "|â€" + _CONTINUATION)
_ALLOWED_CONTROLS = {"\t", "\n", "\r"}


def find_encoding_defect(text: str) -> str | None:
    """A description of the first encoding defect, or None when the text is clean.

    Defects: the replacement character U+FFFD, a control character other than
    tab and newlines, a lone surrogate, UTF-8 mojibake.
    """
    for index, ch in enumerate(text):
        if ch == "\ufffd":
            return f"replacement character at {index}"
        category = unicodedata.category(ch)
        if category == "Cc" and ch not in _ALLOWED_CONTROLS:
            return f"control character U+{ord(ch):04X} at {index}"
        if category == "Cs":
            return f"lone surrogate U+{ord(ch):04X} at {index}"
    match = _MOJIBAKE.search(text)
    if match:
        return f"mojibake {match.group(0)!r} at {match.start()}"
    return None
