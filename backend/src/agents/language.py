"""Language of the user's messages: detection, and what is built on it.

Also here: the language name the conversation title and compaction summary
prompts state (``language_name``), the greeting rule that leaves a
conversation untitled (``is_greeting``), and the script check on a generated
title (``strip_foreign_scripts``).

Question-language detection for the KB prompt's answer-language line.

Multilingual RAG drifts toward English (the "semantic attractor" — measured
in the language-drift literature), and a generic "same language" line is the
weakest counter-measure. The strongest prompt-level move is a dynamic
instruction written IN the target language ("Réponds en français."), which
needs the question's language: py3langid (resident ~2 MB model, BSD), with
a confidence floor so short/ambiguous turns fall back to the generic line
instead of guessing.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from py3langid.langid import MODEL_FILE, LanguageIdentifier

from src.core.logging import logger

# Below this normalized probability the signal is noise ("ok" scores ~0.17):
# the caller falls back to the generic same-language instruction.
MIN_CONFIDENCE = 0.7

_identifier: Optional[LanguageIdentifier] = None
# Cache a load failure so a missing/unreadable model file is not retried on
# every turn (it would never recover within a process).
_load_failed = False


def _get_identifier() -> Optional[LanguageIdentifier]:
    """Resident classifier (lazy singleton).

    Returns None if the pickled model cannot be loaded (e.g. the data file is
    missing from a packaged build); callers then fall back to the generic
    answer-language line instead of crashing the query.
    """
    global _identifier, _load_failed
    if _identifier is None and not _load_failed:
        try:
            _identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
        except Exception:
            # Logged once per process: from here on every KB turn falls back
            # to the generic answer-language line, which a maintainer would
            # otherwise only discover through answers drifting to English.
            _load_failed = True
            logger.warning(
                f"Language detection is unavailable (could not load {MODEL_FILE}); "
                f"KB prompts fall back to the generic answer-language line",
                exc_info=True,
            )
            return None
    return _identifier


def _classify(text: str) -> Optional[tuple]:
    """The classifier's ``(code, probability)`` for ``text``, however unsure,
    or None when it cannot tell (no text, no classifier)."""
    text = (text or "").strip()
    if not text:
        return None
    identifier = _get_identifier()
    if identifier is None:
        return None
    try:
        language, probability = identifier.classify(text)
    except Exception:
        # Per-turn and best-effort: the generic line is the fallback, and the
        # text itself is already in the request's INFO records.
        logger.debug("Language detection failed for this turn", exc_info=True)
        return None
    return language, float(probability)


def detect_language(text: str, min_confidence: float = MIN_CONFIDENCE) -> Optional[str]:
    """ISO 639-1 code of ``text``'s language, or None when unconfident."""
    guess = _classify(text)
    return guess[0] if guess and guess[1] >= min_confidence else None


# English names of the languages an instruction can name. The instruction is
# written in English (the prompts around it are), so the model gets
# "Write the title in French." A detected code outside this table is treated
# as unconfident: the generic same-language line stands in.
LANGUAGE_NAMES = {
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "zh": "Chinese",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ru": "Russian",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
    "pl": "Polish",
    "tr": "Turkish",
    "sv": "Swedish",
    "da": "Danish",
    "no": "Norwegian",
    "fi": "Finnish",
    "cs": "Czech",
    "uk": "Ukrainian",
    "hi": "Hindi",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "he": "Hebrew",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
}

# The title instruction written IN the target language, keyed like
# LANGUAGE_NAMES: the strongest prompt-level counter to a title drifting into
# English (same mechanism as the answer-language lines in ``agents.prompts``).
# It closes the title prompt, right before the question. A language with a
# name but no line here keeps only the English "Write the title in X." line.
TITLE_LANGUAGE_LINES = {
    "fr": "Écris le titre en français.",
    "es": "Escribe el título en español.",
    "zh": "用中文写标题。",
    "de": "Schreibe den Titel auf Deutsch.",
    "it": "Scrivi il titolo in italiano.",
    "pt": "Escreva o título em português.",
    "nl": "Schrijf de titel in het Nederlands.",
}

# What goes into the detector for a conversation's messages: the classifier
# needs no more than this, and the tail is the freshest signal.
_DETECTION_MAX_CHARS = 2000


_ATTACHED_BLOCK_RE = re.compile(
    r"\[Attached file: [^\]\n]*\].*?\[End of attached file\]", re.DOTALL
)
_FENCED_RE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_QUOTED_LINE_RE = re.compile(r"^[ \t]*>.*$", re.MULTILINE)
# "Instruction : <pasted text>" -- the head is the user's, the rest is payload
# once it is clearly longer than the head.
_PAYLOAD_SPLIT_RE = re.compile(r"^(.{3,160}?(?:[:：]|\n))(.+)$", re.DOTALL)
_PAYLOAD_FACTOR = 2


def without_attachments(text: str) -> str:
    """``text`` without its attachment blocks."""
    return _ATTACHED_BLOCK_RE.sub(" ", text or "")


def message_words(text: str) -> str:
    """What a message says, on one line, to name it: without its attachment
    blocks, fenced code and quoted lines. Unlike ``own_words``, which only
    has to tell a language, it keeps what follows a greeting or a colon
    ("Question: what does E47 mean?"), inline code and links."""
    for brought in (_ATTACHED_BLOCK_RE, _FENCED_RE, _QUOTED_LINE_RE):
        text = brought.sub(" ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def _typed_text(text: str) -> str:
    """``text`` without its attachment blocks, code, URLs and quoted lines."""
    text = _ATTACHED_BLOCK_RE.sub(" ", text or "")
    text = _FENCED_RE.sub(" ", text)
    text = _INLINE_CODE_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    return _QUOTED_LINE_RE.sub(" ", text).strip()


def own_words(text: str) -> str:
    """The user's own words in a message, without what they brought along.

    An attached file's text sits inside the human message, and users paste
    code, logs, quotes and links: none of it says what language the user
    speaks. Removed: attachment blocks, fenced and inline code, URLs, quoted
    lines, and a pasted payload following an instruction line ("Summarize
    this text: <text>", a question followed by a traceback) once the payload
    is clearly longer than the instruction.
    """
    text = _typed_text(text)
    split = _PAYLOAD_SPLIT_RE.match(text)
    if split and len(split.group(2).strip()) > _PAYLOAD_FACTOR * len(split.group(1).strip()):
        text = split.group(1)
    return re.sub(r"\s+", " ", text).strip()


def language_code(texts: "str | list[Optional[str]]") -> Optional[str]:
    """Code (a ``LANGUAGE_NAMES`` key) of the language of the user's own words.

    See ``language_name``, which names it; None when unconfident.
    """
    if isinstance(texts, str):
        texts = [texts]
    weights: dict[str, int] = {}
    for text in texts:
        words = own_words(text or "")[-_DETECTION_MAX_CHARS:]
        code = detect_language(words)
        if code in LANGUAGE_NAMES:
            weights[code] = weights.get(code, 0) + len(words)
    if not weights:
        return None
    return max(weights, key=weights.__getitem__)


def language_name(texts: "str | list[Optional[str]]") -> Optional[str]:
    """English name of the language of the user's own words, or None.

    ``texts`` is one message (a title: the first message) or several (a
    summary: the recent user messages). Each message is reduced to the user's
    own words (``own_words``) and detected on its own; the language with the
    most own-words characters wins, so one long pasted text cannot outvote the
    user's sentences. None when no message is confident or the language has no
    entry in ``LANGUAGE_NAMES``: the caller then writes the generic "same
    language as the user's messages" line -- never a default language, never
    the language of an attachment.
    """
    code = language_code(texts)
    return LANGUAGE_NAMES[code] if code else None


# The languages a user asks an answer in, as English, French, Spanish, German,
# Italian, Portuguese and Dutch name them (accents removed, as ``_normalize``
# does), beside the English names of ``LANGUAGE_NAMES``.
_REQUESTED_NAMES = (
    "anglais francais espagnol allemand italien portugais neerlandais chinois japonais russe arabe "
    "ingles frances espanol castellano aleman italiano portugues neerlandes chino japones ruso "
    "englisch franzosisch spanisch deutsch italienisch portugiesisch niederlandisch chinesisch "
    "japanisch russisch arabisch inglese francese spagnolo tedesco portoghese olandese cinese "
    "giapponese russo arabo espanhol alemao holandes chines engels frans spaans duits italiaans "
    "portugees nederlands chinees japans"
).split()
_IN_LANGUAGE = (
    r"(?:into|in het|in|en|em|auf) (?:"
    + "|".join(sorted({*_REQUESTED_NAMES, *(n.lower() for n in LANGUAGE_NAMES.values())}))
    + r")"
)
# The verbs that ask for an answer or a translation, in the same seven
# languages (accents removed): "Answer in Spanish", "réponds-moi en anglais",
# "translate this into German", "antworte bitte auf Französisch". They ask
# wherever they stand in the clause.
_ANSWER_VERBS = (
    "answer reply respond translate "
    "reponds repondez repondre reponde traduis traduisez traduire "
    "responde responda respondeme contesta conteste contestame traduce traduzca traducelo "
    "antworte antworten antwortet ubersetze ubersetz ubersetzen "
    "rispondi risponda rispondere rispondimi traduci traduca tradurre "
    "traduza traduz traduzir "
    "antwoord beantwoord vertaal"
).split()
# The verbs that make something the user reads: "Write a cover letter in
# German", "Écris un poème en anglais". They ask only when they open the
# request: "How do I write hello in Japanese?" and "I'm learning to write in
# Spanish" ask about a language, in the user's own.
_WRITE_VERBS = (
    "write summarize summarise ecris ecrivez resume resumez escribe escriba escribeme "
    "resumeme schreibe schreib fasse scrivi scriva riassumi escreva escreve resuma schrijf"
).split()
# The verbs that explain: they open the request too, and their object is the
# matter at hand ("Explique-moi ça en anglais", "explain it in French"). With
# a noun, the language is what is explained: "Can you explain the subjunctive
# in Spanish?" asks about Spanish grammar.
_EXPLAIN_VERBS = (
    "explain explique expliquez explica explicame erklare erklar spiega spieghi spiegami"
).split()
_PRONOUNS = (
    "it this that them me us all everything again moi ca cela le la les tout nous lui encore "
    "lo eso esto todo nos mir es das dies alles uns nochmal mi questo quello tutto ancora isso "
    "isto tudo het dit dat mij"
).split()
# Words a bare request may carry around its language ("In English please").
_COURTESY = (
    r"(?:please|pls|plz|only|svp|stp|sil (?:te|vous) plait|seulement|por favor|solo|bitte|nur"
    r"|per favore|alsjeblieft|graag)"
)
# What may open a request before its verb: "Now write it in French", "Can
# you explain it in Spanish?", "Peux-tu écrire la lettre en anglais ?".
_LEAD = (
    r"(?:(?:" + _COURTESY + r"|now|then|and|so|ok|okay|also|just|maintenant|alors|et|puis|ahora"
    r"|y|luego|jetzt|und|dann|ora|e|poi|agora|entao|nu|dan) )*"
    r"(?:(?:can|could|would|will) (?:you|u) |(?:peux|pourrais) tu |(?:pouvez|pourriez) vous "
    r"|tu (?:peux|pourrais) |vous pouvez |(?:me )?(?:puedes|podrias|puede|podria) "
    r"|(?:kannst|konntest) du |(?:konnen|konnten) sie |(?:mi )?(?:puoi|potresti) "
    r"|(?:voce )?(?:pode|podes|poderia) |kun je |kunt u )?"
)
# What may follow the language in a request: the end of the clause, courtesy,
# or what the request goes on with ("in German for this job"), never a noun
# the language qualifies ("in Portuguese culture").
_TAIL = (
    r"(?: " + _COURTESY + r")*(?: (?:for|to|and|with|so|pour|et|avec|para|y|con|fur|und|mit"
    r"|per|e|voor|met)(?: \w+)*)?"
)
# "in <language>" a few words after an answer verb, within one clause...
_ASKED_RE = re.compile(
    r"\b(?:" + "|".join(_ANSWER_VERBS) + r")(?: \w+){0,5} " + _IN_LANGUAGE + r"\b"
)
# ...or after a writing or explaining verb that opens the clause...
_OPENING_RE = re.compile(
    _LEAD
    + r"(?:(?:"
    + "|".join(_WRITE_VERBS)
    + r")(?: \w+){0,5}|(?:"
    + "|".join(_EXPLAIN_VERBS)
    + r")(?: (?:"
    + "|".join(_PRONOUNS)
    + r")){0,3}) "
    + _IN_LANGUAGE
    + _TAIL
)
# ...or as a whole clause of its own ("Quick question. In French, please.").
_BARE_RE = re.compile(rf"(?:{_COURTESY} )*{_IN_LANGUAGE}(?: {_COURTESY})*")
# The same requests in Chinese: "请用英语回答", "翻译成法语". "用英语怎么说谢谢？"
# (how do you say thank you in English) asks for nothing.
_ZH_LANGUAGES = (
    "英语 英文 中文 汉语 法语 法文 西班牙语 西班牙文 德语 德文 意大利语 葡萄牙语 日语 日文 "
    "韩语 俄语 阿拉伯语 荷兰语"
).split()
_ZH_ASKED_RE = re.compile(
    r"用(?:" + "|".join(_ZH_LANGUAGES) + r")来?(?:回答|回复|作答|答复|写|解释|说明|总结|讲|翻译)"
    r"|(?:翻译|译)成(?:" + "|".join(_ZH_LANGUAGES) + r")"
)
# What ends a clause: "Il est nul en anglais, que faire ?" holds no request.
_CLAUSE_END_RE = re.compile(r"[.!?;:,\n\u3002\uff01\uff1f\uff0c\uff1a]+")
# "Instruction: <pasted text>": a request in the pasted text is not the user's.
_INSTRUCTION_RE = re.compile(r"^(.{3,160}?[:：])(.+)$", re.DOTALL)


def _request_words(text: str) -> str:
    """The typed text of a message where a request for a language counts:
    without a pasted text following an instruction ending in a colon
    ("Résume ce mail : Hi team, please reply in English…") once it is clearly
    longer than the instruction. Unlike ``own_words``, a question's next lines
    stay ("What does E47 mean?\n… Reply in French.")."""
    typed = _typed_text(text)
    split = _INSTRUCTION_RE.match(typed)
    if split and len(split.group(2).strip()) > _PAYLOAD_FACTOR * len(split.group(1).strip()):
        return split.group(1)
    return typed


def names_an_answer_language(text: str) -> bool:
    """Whether the user's text asks for an answer in a language ("answer in
    Spanish", "réponds en anglais", "write it in German", "In English
    please.", "请用英语回答"): the language it is written in may then not be
    the one the user wants to read. Naming a language is not asking for it
    ("restaurants in French Polynesia", "how do you say thank you in
    Japanese?", "explain the subjunctive in Spanish"): the clause needs an
    answer or translation verb before it, a writing or explaining verb that
    opens it (``_OPENING_RE``), or to be nothing but the request. A request
    inside a pasted text does not count (``_request_words``)."""
    for clause in _CLAUSE_END_RE.split(_request_words(text)):
        words = _normalize(clause)
        if (
            _ASKED_RE.search(words)
            or _OPENING_RE.fullmatch(words)
            or _BARE_RE.fullmatch(words)
            or _ZH_ASKED_RE.search(words)
        ):
            return True
    return False


def _folded(text: str) -> str:
    """Lowercase, accents removed: "Cómo" and "como" are one word."""
    text = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(c for c in text if not unicodedata.combining(c))


# Function words of the languages an answer-language line exists for: what a
# sentence holds and a string of keywords or product names does not. Compared
# with accents removed (``_folded``): a question is often typed without them.
_FUNCTION_WORDS = {
    code: frozenset(_folded(words).split())
    for code, words in {
        "en": (
            "the a an of to in on is are was were be been do does did have has can could should "
            "would will what which who when where why how my your his our their it this that "
            "these and or for with from about not i you we they me there at by if than any"
        ),
        "fr": (
            "le la les un une des du de et ou est sont était a ai as ont au aux en dans sur pour "
            "avec sans par que qui quoi quel quelle quels quelles quand où comment pourquoi "
            "combien je tu il elle on nous vous ils elles mon ma mes ton ta tes son sa ses ce "
            "cette ces ne pas plus moi toi me te lui leur se y qu"
        ),
        "es": (
            "el la los las un una unos unas de del y o es son era está están ha he han a al en "
            "con sin por para que qué quién cuál cuáles cuándo dónde cómo cuánto cuánta yo tú "
            "él ella mi mis tu tus su sus este esta estos lo le me se no más hay"
        ),
        "de": (
            "der die das den dem des ein eine einen einem einer und oder ist sind war hat haben "
            "kann soll wird werden im am in an auf für mit ohne von vom zu zum zur bei aus was "
            "wer wie wo wann warum welche welcher welches wieviel ich du er sie es wir ihr mein "
            "meine dein nicht noch mehr mir man"
        ),
        "it": (
            "il lo la i gli le un una uno di del della dei delle e o è sono era ha ho hanno a al "
            "alla in nel nella con senza per da dal che chi cosa quale quali quando dove come "
            "perché quanto quanta io tu lui lei mio mia tuo suo questo questa non più mi si ci"
        ),
        "pt": (
            "o a os as um uma uns umas de do da dos das e ou é são era está tem ao em no na nos "
            "nas com sem por para que quem qual quais quando onde como quanto quanta eu você ele "
            "ela meu minha seu sua este esta isso não mais me se"
        ),
        "nl": (
            "de het een en of is zijn was heeft hebben kan moet wordt in op aan van voor met "
            "zonder bij uit naar te wat wie hoe waar wanneer waarom welke welk hoeveel ik jij je "
            "hij zij wij mijn jouw deze dit dat niet nog meer mij er hem"
        ),
    }.items()
}


# Verbs an English request opens with: an imperative may hold no function word
# ("Explain quantum computing simply"). No other language of the table spells
# them, so each counts as two function words and outweighs a single word shared
# with a language outside the table.
_ENGLISH_REQUEST_VERBS = frozenset(
    "please explain tell give show find write make list search".split()
)

# From this many words on, or in a script other than Latin, a confident
# detection outside ``_FUNCTION_WORDS`` is believed over the function words
# its language shares with them (Danish "er" and "en" are Dutch words too; the
# English words of "Python 中的 list 和 tuple 有什么区别？" do not make it English).
_SENTENCE_WORDS = 8


def question_language(text: str) -> Optional[str]:
    """The language to answer ``text`` in, or None when nothing tells.

    Stricter than ``detect_language`` on the few words a query often is: the
    classifier is confidently wrong on keywords and names ("Bordeaux wine
    regions" is French at 0.99999, "Bosch dishwasher error" German), which no
    threshold sorts out. Measured on ``tests/fixtures/answer_language_corpus.json``
    (everyday questions in seven languages, keyword queries), held by
    ``test_answer_language.py``.

    - The function words decide, with the English request verbs and "¿" or
      "¡" for Spanish; on a tie the confident classifier settles it ("Tu
      peux me donner un exemple ?" shares "tu", "me", "un" with Spanish, and
      is French at 1.0).
    - A confident language outside ``_FUNCTION_WORDS`` is believed from
      ``_SENTENCE_WORDS`` words on, or in a script other than Latin.
    - A single function word decides only when the classifier does not place
      the text in a language outside the table ("Co to jest E47?" is not
      English for its "to").
    - Without any, the classifier is believed for English and for a text
      with an accented or non-Latin letter; unaccented keywords in another
      language tell nothing ("rimborso volo cancellato" scores as high as
      "Bosch dishwasher error").
    """
    guess = _classify(text)
    code = guess[0] if guess and guess[1] >= MIN_CONFIDENCE else None
    tokens = re.findall(r"\w+", _folded(text))
    if code and code not in _FUNCTION_WORDS:
        if len(tokens) >= _SENTENCE_WORDS or any(
            _script(c) not in (None, "LATIN") for c in text or ""
        ):
            return code
    hits = {c: sum(t in known for t in tokens) for c, known in _FUNCTION_WORDS.items()}
    hits["en"] += 2 * sum(t in _ENGLISH_REQUEST_VERBS for t in tokens)
    if "¿" in (text or "") or "¡" in (text or ""):
        hits["es"] += 1
    best = max(hits.values())
    if best == 0:
        accented = any(ord(c) > 127 and c.isalpha() for c in text or "")
        return code if code == "en" or accented else None
    top = [c for c, count in hits.items() if count == best]
    if code in top:
        return code
    if best == 1 and guess and guess[0] not in _FUNCTION_WORDS:
        # One word a language outside the table shares with one inside it
        # (Polish "to", Danish "er") does not outvote the classifier: its
        # language when it is sure, else nothing.
        return code
    return top[0] if len(top) == 1 else None


def language_deciding_text(texts: "list[str]") -> str:
    """Of the messages the user sent, in order, the text that says which
    language to answer in: the latest one that tells, by asking for a
    language (its typed text) or by its own words' known language
    (``question_language``). A request older than a message that tells does
    not count: "Translate into French: good morning" two messages before an
    English question is done with. ``""`` when none tells: the generic
    same-language line is better than a guess."""
    for text in reversed(texts):
        if names_an_answer_language(text):
            return _typed_text(text)
        words = own_words(text)[-_DETECTION_MAX_CHARS:]
        if question_language(words):
            return words
    return ""


# ---------------------------------------------------------------------------
# Greeting detection (a first message that says nothing a title could use)
# ---------------------------------------------------------------------------

_GREETING_PHRASES = (
    "good morning",
    "good afternoon",
    "good evening",
    "good day",
    "buenos dias",
    "buenas tardes",
    "buenas noches",
    "guten tag",
    "guten morgen",
    "guten abend",
    "bonjour",
    "bonsoir",
    "salut",
    "coucou",
    "hello",
    "hi",
    "hey",
    "hola",
    "ciao",
    "hallo",
    "yo",
    "buenas",
    "你好",
    "您好",
    "嗨",
    "哈喽",
    "早上好",
    "晚上好",
    "下午好",
    "早安",
    "晚安",
)
_SMALL_TALK_PHRASES = (
    "comment ca va",
    "comment vas tu",
    "comment allez vous",
    "comment tu vas",
    "tu vas bien",
    "vous allez bien",
    "ca va",
    "ca roule",
    "how are you doing",
    "how are you",
    "hows it going",
    "how is it going",
    "whats up",
    "how do you do",
    "como estas",
    "como esta usted",
    "como va",
    "que tal",
    "que onda",
    "tout le monde",
    "a tous",
    "everyone",
    "everybody",
    "there",
    "todos",
    "你好吗",
    "你还好吗",
    "最近怎么样",
    "怎么样",
    "大家",
)
_INTRO_PHRASES = (
    "presente toi",
    "presentez vous",
    "qui es tu",
    "qui etes vous",
    "introduce yourself",
    "who are you",
    "tell me about yourself",
    "presentate",
    "quien eres",
    "你是谁",
    "介绍一下你自己",
    "自我介绍",
)


def _normalize(text: str) -> str:
    """Lowercase, accents and apostrophes removed, other non-word runs a space."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("'", "").replace("’", "")
    return re.sub(r"[\W_]+", " ", text).strip()


def _alternation(phrases) -> "re.Pattern[str]":
    ordered = sorted({_normalize(p) for p in phrases}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(p) for p in ordered) + r")(?!\w)")


_GREETING_RE = _alternation(_GREETING_PHRASES)
_SMALL_TALK_RE = _alternation(_SMALL_TALK_PHRASES)
_INTRO_RE = _alternation(_INTRO_PHRASES)
# The only words a "present yourself" request may keep around the request
# ("in two sentences, please"): anything else is a real subject ("and explain
# physics", "in Star Wars") and the message gets a title.
_INTRO_TAIL_WORDS = frozenset(
    "en in un une one a two three deux trois dos tres 1 2 3 phrase phrases sentence "
    "sentences frase frases mot mots word words ligne lignes line lines brievement "
    "briefly brevemente short shortly quickly rapidement please stp svp por favor sil "
    "te vous plait pls moi me 请 一下 吧".split()
)


def is_greeting(text: str) -> bool:
    """True when ``text`` is a greeting a title cannot be drawn from.

    Two shapes, both from a small multilingual word list (fr, en, es, de, zh):
    a message made only of greetings and small talk ("Hi", "Salut, ca va ?",
    "How are you?"), and a greeting followed by a request to introduce
    oneself ("Bonjour ! Presente-toi en deux phrases."), which says nothing
    about a subject either. A greeting followed by a real question is not one:
    that message has a topic and gets a title.
    """
    normalized = _normalize(text or "")
    if not normalized or _GREETING_RE.match(normalized) is None:
        return False
    rest = _SMALL_TALK_RE.sub(" ", _GREETING_RE.sub(" ", normalized)).strip()
    if not rest:
        return True
    if not _INTRO_RE.search(rest):
        return False
    return all(word in _INTRO_TAIL_WORDS for word in _INTRO_RE.sub(" ", rest).split())


# ---------------------------------------------------------------------------
# Script validation of a generated title
# ---------------------------------------------------------------------------

_SCRIPT_PREFIXES = (
    "LATIN",
    "CJK",
    "HIRAGANA",
    "KATAKANA",
    "HANGUL",
    "CYRILLIC",
    "ARABIC",
    "GREEK",
    "HEBREW",
    "DEVANAGARI",
    "THAI",
)


def _script(char: str) -> Optional[str]:
    """Script of a letter (None for digits, punctuation, spaces)."""
    if not char.isalpha():
        return None
    try:
        name = unicodedata.name(char)
    except ValueError:
        return None
    for prefix in _SCRIPT_PREFIXES:
        if name.startswith(prefix):
            return prefix
    return "OTHER"


def strip_foreign_scripts(title: str, source: str) -> str:
    """Drop from ``title`` the letters of a script ``source`` does not use.

    A small model sometimes slips a word of another script into a title
    (two Han characters after a French title, for a French message). The
    script is the deterministic part of "wrong language": a title letter of a
    script absent from the user's message cannot belong there. A Japanese
    message writes Han and kana both. Digits and punctuation are kept; the
    leftover spaces are collapsed.
    """
    allowed = {_script(c) for c in source} - {None}
    # Latin is always welcome: product and technical names ("iPhone",
    # "Docker", "Python") appear in titles of every language.
    allowed.add("LATIN")
    if allowed & {"HIRAGANA", "KATAKANA"}:
        allowed |= {"HIRAGANA", "KATAKANA", "CJK"}
    kept = []
    for i, c in enumerate(title):
        script = _script(c)
        if script is None or script in allowed or c == "µ":
            kept.append(c)
        elif script == "GREEK" and "GREEK" not in {
            _script(n) for n in title[max(i - 1, 0) : i] + title[i + 1 : i + 2]
        }:
            # A lone Greek letter is a symbol (pi, lambda), not a word.
            kept.append(c)
    return re.sub(r"\s+", " ", "".join(kept)).strip()
