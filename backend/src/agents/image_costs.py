"""What an image costs in a conversation, stored in its message and corrected.

An image's cost is what it weighs in the context window: thousands of tokens
on a dynamic-resolution model (a phone photo read at 2000 x 1500 is about
2,900 tokens on Qwen3-VL), 256 on Gemma 3. ``count_tokens_approximately``
charges every image 85 tokens (``ESTIMATOR_IMAGE_TOKENS``): the chars/4
estimator never sees an image's real weight, so every consumer of a request's
size adds the images apart, at the cost this module gives them.

Where the cost lives
--------------------
In the user message that carries the images:
``additional_kwargs["erudi_image_costs"]`` (``IMAGE_COSTS_KWARG``) holds one
entry per image part, in order::

    {"sha256", "family", "n", "measured", "width", "height"}

``sha256`` names the bytes the model reads, ``width``/``height`` their size,
``family`` the rule ``n`` was computed or measured for
(``src.engines.image_tokens``), ``measured`` whether a server's usage
corrected it. The entries are written when the message is sent
(``cost_entries``, the formula of the loaded model), and replaced in the
thread when a request's usage corrects them (``image_corrections``; the
message is written back under its id, which LangGraph's ``add_messages``
replaces in place).

What an image costs a request (``ImagePricer``)
-----------------------------------------------
* stored for the loaded model's family: the stored ``n``;
* stored for another family (the conversation changed model), or not stored
  (a message written before costs were stored): the loaded model's formula,
  on the stored size or the size read from the image itself;
* a pricer that knows no model reads the stored ``n``, else the unknown
  fallback (2,048: an over-estimate).

The correction, without circularity
-----------------------------------
Each request is stamped (``request_image_stamp``) with the estimator's charge
for its images (85 each), the sum of the costs already measured, and the new
images (no measured cost for the loaded family) with their formula. When a
request carried no new image, its text ratio is measured with the images
taken out of both sides (``text_ratio``, the pattern of the knowledge-base
block): ``r = (usage - sum of the image costs) / (estimate - 85 per image)``.
When it carried new images, it measures no ratio; instead the share of the
usage that is not text -- ``usage - r x the text's estimate - the costs
already measured`` -- goes to the new images in proportion to their formula,
each bounded to [0.5x, 2x] its formula (``attribute_image_share``): one
equation, one unknown, and a formula wrong by more than that factor is
treated as a measurement error, not a fact.

Pure: no LangChain, no I/O (the size of an image without a stored entry is
read through ``src.utils.model_images.image_facts``, imported when needed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from src.engines.image_tokens import (
    UNKNOWN_FAMILY_PATCHES,
    UNKNOWN_FAMILY_TOKENS,
    ImageTokenRule,
)

# The encoder's patches per token of a cost a pricer that knows no model
# reads (Qwen's 2 x 2).
UNKNOWN_PATCHES_PER_TOKEN = UNKNOWN_FAMILY_PATCHES // UNKNOWN_FAMILY_TOKENS

# The user message's stored costs.
IMAGE_COSTS_KWARG = "erudi_image_costs"
# On the copy of a message a request sends with some of its images left out
# (``middleware.images_as_sent``): the index, in the original message, of
# each image the copy keeps, so a correction is written on the right one.
IMAGE_PART_INDEXES_KWARG = "erudi_image_part_indexes"
# What ``count_tokens_approximately`` charges an image (its
# ``tokens_per_image`` default), inside every chars/4 estimate.
ESTIMATOR_IMAGE_TOKENS = 85
# A measured cost is kept within these factors of its formula.
CORRECTION_FLOOR = 0.5
CORRECTION_CEILING = 2.0

# The stamp keys a request with images carries (``Erudi_Chat_OpenAI``):
# the estimator's charge for its images, the sum of their costs already
# measured, and its new images as ``[message id, part index, formula]``.
REQUEST_IMAGE_EST_KEY = "erudi_request_image_est"
REQUEST_IMAGE_REAL_KEY = "erudi_request_image_real"
REQUEST_NEW_IMAGES_KEY = "erudi_request_new_images"

_IMAGE_PART_TYPES = frozenset({"image", "image_url"})


def image_parts(content: Any) -> list:
    """The image parts of a message's content, in order."""
    if not isinstance(content, list):
        return []
    return [p for p in content if isinstance(p, dict) and p.get("type") in _IMAGE_PART_TYPES]


def _part_url(part: dict) -> str:
    value = part.get("image_url")
    if isinstance(value, dict):
        value = value.get("url")
    if not isinstance(value, str):
        value = part.get("url") or part.get("data") or ""
    return value if isinstance(value, str) else ""


def _facts(part: dict):
    from src.utils.model_images import image_facts

    return image_facts(_part_url(part))


def cost_entries(content: Any, rule: ImageTokenRule) -> List[dict]:
    """The entries a new user message stores for its images: the loaded
    model's formula on the size of each copy the model reads, not measured
    yet. Blocking (each image's header is read): threadpool."""
    entries = []
    for part in image_parts(content):
        facts = _facts(part)
        entries.append(
            {
                "sha256": facts.sha256,
                "family": rule.family,
                "n": rule.tokens(facts.width, facts.height),
                "measured": False,
                "width": facts.width,
                "height": facts.height,
            }
        )
    return entries


def _valid_entry(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("n"), int)
        and not isinstance(entry.get("n"), bool)
        and entry["n"] > 0
        and isinstance(entry.get("family"), str)
    )


def stored_entries(message: Any) -> Optional[list]:
    """The message's stored entries, one per image part, or ``None`` when
    they are missing or do not match its image parts."""
    kwargs = getattr(message, "additional_kwargs", None) or {}
    entries = kwargs.get(IMAGE_COSTS_KWARG)
    parts = image_parts(getattr(message, "content", None))
    if not isinstance(entries, list) or len(entries) != len(parts):
        return None
    if not all(_valid_entry(e) for e in entries):
        return None
    return entries


def _size(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


@dataclass(frozen=True)
class PartCost:
    """One image part's cost in a request: ``n`` tokens, ``measured`` for the
    loaded family, ``formula`` the loaded model's own count for it, and
    ``patches`` the encoder's work behind that formula
    (``ImageTokenRule.patches``)."""

    n: int
    measured: bool
    formula: int
    patches: int


@dataclass(frozen=True)
class ImagePricer:
    """What the images of a message cost a request, for the loaded model
    (``rule``; ``None``: a model this pricer does not know)."""

    rule: Optional[ImageTokenRule] = None

    def costs(self, message: Any) -> List[PartCost]:
        """One ``PartCost`` per image part of ``message``, in order. An image
        without a stored entry has its header read (``needs_facts``):
        threadpool, or ``warm_image_facts`` first."""
        parts = image_parts(getattr(message, "content", None))
        if not parts:
            return []
        entries = stored_entries(message)
        out = []
        for i, part in enumerate(parts):
            entry = entries[i] if entries is not None else None
            out.append(self._cost(part, entry))
        return out

    def _cost(self, part: dict, entry: Optional[dict]) -> PartCost:
        if self.rule is None:
            if entry is not None:
                n = entry["n"]
                return PartCost(n, entry.get("measured") is True, n, n * UNKNOWN_PATCHES_PER_TOKEN)
            return PartCost(
                UNKNOWN_FAMILY_TOKENS, False, UNKNOWN_FAMILY_TOKENS, UNKNOWN_FAMILY_PATCHES
            )
        if entry is not None:
            width, height = _size(entry.get("width")), _size(entry.get("height"))
        else:
            facts = _facts(part)
            width, height = facts.width, facts.height
        formula = self.rule.tokens(width, height)
        patches = self.rule.patches(width, height)
        if entry is not None and entry["family"] == self.rule.family:
            return PartCost(entry["n"], entry.get("measured") is True, formula, patches)
        return PartCost(formula, False, formula, patches)

    def tokens(self, message: Any) -> int:
        """The tokens the images of ``message`` cost a request."""
        return sum(c.n for c in self.costs(message))

    def bound_tokens(self, message: Any) -> int:
        """An upper bound of the same: a measured cost as it is, any other
        at ``CORRECTION_CEILING`` times its formula (the most a correction
        would make of it)."""
        return sum(_bound(c) for c in self.costs(message))

    def encoder_patches(self, message: Any) -> List[int]:
        """The encoder's work on each image of ``message``, in patches, at
        the same bound: its formula's patches scaled by its bound over its
        formula (a measured Gemma 3 image stays 4,096 patches, an unmeasured
        Qwen image is twice its formula's)."""
        out = []
        for cost in self.costs(message):
            bound = _bound(cost)
            out.append(
                math.ceil(cost.patches * bound / cost.formula) if cost.formula > 0 else cost.patches
            )
        return out


def _bound(cost: PartCost) -> int:
    return cost.n if cost.measured else math.ceil(CORRECTION_CEILING * cost.n)


def needs_facts(messages: Iterable[Any]) -> bool:
    """Whether pricing ``messages`` would read an image's header: an image
    whose message stores no cost (one sent before costs were stored)."""
    return any(
        image_parts(getattr(m, "content", None)) and stored_entries(m) is None
        for m in messages or ()
    )


def warm_image_facts(messages: Iterable[Any]) -> None:
    """Read the header of every image ``needs_facts`` finds, into
    ``image_facts``'s cache, so pricing them later never reads one. Blocking:
    a worker thread."""
    for message in messages or ():
        if stored_entries(message) is None:
            for part in image_parts(getattr(message, "content", None)):
                _facts(part)


# --------------------------------------------------------------------------- measurement


def text_ratio(
    input_tokens: int,
    est: int,
    *,
    image_est: int = 0,
    image_real: int = 0,
    kb_est: int = 0,
    kb_real: int = 0,
) -> Optional[float]:
    """The real tokens per estimated token of a request's text: the
    request's images (estimated ``image_est``, costing ``image_real``) and
    its knowledge-base block taken out of both sides. ``None`` when nothing
    of the text is left to measure. Unclamped."""
    rest_est = est - image_est - kb_est
    rest_real = input_tokens - image_real - kb_real
    if rest_est < 1 or rest_real <= 0:
        return None
    return rest_real / rest_est


def attribute_image_share(
    input_tokens: int, *, text_tokens: float, known_tokens: int, formulas: Sequence[int]
) -> List[int]:
    """The measured costs of a request's new images: what the usage leaves
    once the text and the images already measured are taken out, shared in
    proportion to their formulas, each bounded to
    [``CORRECTION_FLOOR``, ``CORRECTION_CEILING``] times its formula."""
    total = sum(formulas)
    if total <= 0:
        return [max(1, f) for f in formulas]
    share = input_tokens - text_tokens - known_tokens
    out = []
    for formula in formulas:
        value = round(share * formula / total)
        low = math.ceil(CORRECTION_FLOOR * formula)
        high = math.floor(CORRECTION_CEILING * formula)
        out.append(min(high, max(low, value)))
    return out


def _original_indexes(message: Any) -> Optional[list]:
    """The original index of each image a sent copy kept
    (``IMAGE_PART_INDEXES_KWARG``), or ``None`` for a message sent whole."""
    kwargs = getattr(message, "additional_kwargs", None) or {}
    indexes = kwargs.get(IMAGE_PART_INDEXES_KWARG)
    parts = image_parts(getattr(message, "content", None))
    if not isinstance(indexes, list) or len(indexes) != len(parts):
        return None
    if not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in indexes):
        return None
    return indexes


def request_image_stamp(messages: Iterable[Any], pricer: ImagePricer) -> dict:
    """The image keys of a request's stamp, over the messages AS SENT (an
    image a middleware replaced by its marker is not there; a new image is
    named by its index in the original message): empty without images."""
    count = 0
    known = 0
    new: List[list] = []
    for message in messages:
        original = _original_indexes(message)
        for index, cost in enumerate(pricer.costs(message)):
            count += 1
            if cost.measured:
                known += cost.n
            else:
                position = original[index] if original is not None else index
                new.append([getattr(message, "id", None), position, cost.formula])
    if not count:
        return {}
    stamp = {
        REQUEST_IMAGE_EST_KEY: count * ESTIMATOR_IMAGE_TOKENS,
        REQUEST_IMAGE_REAL_KEY: known,
    }
    if new:
        stamp[REQUEST_NEW_IMAGES_KEY] = new
    return stamp


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def image_corrections(
    stamp: dict,
    input_tokens: int,
    text_ratio_value: float,
    *,
    est: int,
    kb_est: int = 0,
    kb_real: int = 0,
) -> List[Tuple[Any, int, int]]:
    """``[(message id, part index, measured cost)]`` for the new images of a
    request stamped with ``stamp`` (its image keys), estimated at ``est``
    (its whole chars/4 estimate) with a knowledge-base block of ``kb_est``
    estimated and ``kb_real`` real tokens, from its usage ``input_tokens``
    and the text ratio ``text_ratio_value`` (the conversation's last
    measured one): the text costs ``r x (est - images - block) + the block's
    real size``, and the rest of the usage, less the images already
    measured, is the new images' (``attribute_image_share``). Empty when the
    request named no new image."""
    new = stamp.get(REQUEST_NEW_IMAGES_KEY)
    if not isinstance(new, list) or not new or input_tokens <= 0:
        return []
    text_est = _int(est) - _int(stamp.get(REQUEST_IMAGE_EST_KEY)) - _int(kb_est)
    text_tokens = text_ratio_value * max(0, text_est) + _int(kb_real)
    valid = [item for item in new if isinstance(item, list) and len(item) == 3]
    measured = attribute_image_share(
        input_tokens,
        text_tokens=text_tokens,
        known_tokens=_int(stamp.get(REQUEST_IMAGE_REAL_KEY)),
        formulas=[_int(item[2]) for item in valid],
    )
    return [
        (item[0], item[1], n)
        for item, n in zip(valid, measured)
        if item[0] is not None and isinstance(item[1], int) and n > 0
    ]


def corrected_entries(message: Any, measured: dict, rule: ImageTokenRule) -> List[dict]:
    """The entries ``message`` stores once ``measured`` (``{part index:
    cost}``) corrected some of its images for ``rule``'s family: each other
    image keeps its entry when it is of that family, and gets the formula
    otherwise. Blocking when an image has no entry (its header is read)."""
    entries = stored_entries(message)
    out = []
    for index, part in enumerate(image_parts(getattr(message, "content", None))):
        entry = dict(entries[index]) if entries is not None else None
        if entry is None or entry.get("family") != rule.family:
            if entry is None:
                facts = _facts(part)
                entry = {"sha256": facts.sha256, "width": facts.width, "height": facts.height}
            entry.update(
                family=rule.family,
                n=rule.tokens(_size(entry.get("width")), _size(entry.get("height"))),
                measured=False,
            )
        if index in measured:
            entry.update(n=measured[index], measured=True)
        out.append(entry)
    return out
