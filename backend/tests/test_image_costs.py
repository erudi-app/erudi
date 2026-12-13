"""What an image costs a conversation: the stored cost, the pricer, the correction.

The text ratio and the attribution are pure functions
(``src.agents.image_costs``), tested here without LangChain; the formulas they
start from are read from fixture configs (``test_image_token_rules.py``).
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pytest

from src.agents import image_costs
from src.agents.image_costs import (
    CORRECTION_CEILING,
    CORRECTION_FLOOR,
    ESTIMATOR_IMAGE_TOKENS,
    IMAGE_COSTS_KWARG,
    ImagePricer,
    attribute_image_share,
    cost_entries,
    image_corrections,
    request_image_stamp,
    text_ratio,
)
from src.engines.image_tokens import UNKNOWN_FAMILY_TOKENS, rule_from_hf_configs

pytestmark = pytest.mark.unit

CONFIGS = json.loads(
    (Path(__file__).parent / "fixtures" / "image_token_configs.json").read_text(encoding="utf-8")
)


def _mlx_rule(name):
    entry = CONFIGS[name]
    return rule_from_hf_configs(
        entry["config"], entry["preprocessor_config"], entry["processor_config"]
    )


QWEN3 = _mlx_rule("qwen3_vl")
GEMMA3 = _mlx_rule("gemma3")


def _png_url(width, height):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class _Msg:
    """A message as the pure module reads it: content, kwargs, id."""

    def __init__(self, content, entries=None, msg_id="h1", kind="human"):
        self.content = content
        self.additional_kwargs = {IMAGE_COSTS_KWARG: entries} if entries is not None else {}
        self.id = msg_id
        self.type = kind


def _content(*urls, text="what is it?"):
    return [{"type": "text", "text": text}] + [
        {"type": "image_url", "image_url": {"url": url}} for url in urls
    ]


# ===================== the stored cost and the pricer =====================


def test_the_entries_are_computed_from_the_copy_the_model_reads():
    url = _png_url(64, 48)
    entries = cost_entries(_content(url), QWEN3)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["family"] == QWEN3.family
    assert entry["n"] == QWEN3.tokens(64, 48)
    assert (entry["width"], entry["height"]) == (64, 48)
    assert entry["measured"] is False
    assert len(entry["sha256"]) == 64


def test_no_image_no_entry():
    assert cost_entries("plain question", QWEN3) == []
    assert cost_entries(_content(), QWEN3) == []


def test_an_image_pillow_cannot_read_costs_the_fallback_and_keeps_an_identity():
    entries = cost_entries(_content("data:image/png;base64,iVBORw0KGgoAAAANS"), QWEN3)
    assert entries[0]["n"] == UNKNOWN_FAMILY_TOKENS
    assert entries[0]["width"] is None
    assert len(entries[0]["sha256"]) == 64


def _entry(n, family, *, measured=True, width=2000, height=1500):
    return {
        "sha256": "0" * 64,
        "family": family,
        "n": n,
        "measured": measured,
        "width": width,
        "height": height,
    }


def test_a_stored_cost_of_the_loaded_family_is_read_as_stored():
    message = _Msg(_content("data:image/png;base64,AAAA"), [_entry(3100, QWEN3.family)])
    assert ImagePricer(QWEN3).tokens(message) == 3100


def test_a_cost_stored_for_another_family_is_recomputed_by_the_loaded_formula():
    """Never a Gemma 256 read under a Qwen."""
    message = _Msg(_content("data:image/png;base64,AAAA"), [_entry(256, GEMMA3.family)])
    assert ImagePricer(QWEN3).tokens(message) == 2914
    assert ImagePricer(GEMMA3).tokens(message) == 256


def test_an_image_without_a_stored_cost_is_costed_by_the_formula_of_its_size():
    message = _Msg(_content(_png_url(64, 48)))
    assert ImagePricer(QWEN3).tokens(message) == QWEN3.tokens(64, 48)


def test_a_pricer_that_knows_no_model_reads_the_stored_cost_else_the_fallback():
    stored = _Msg(_content("data:image/png;base64,AAAA"), [_entry(3100, QWEN3.family)])
    bare = _Msg(_content("data:image/png;base64,AAAA"))
    assert ImagePricer().tokens(stored) == 3100
    assert ImagePricer().tokens(bare) == UNKNOWN_FAMILY_TOKENS


def test_entries_that_do_not_match_the_image_parts_are_ignored():
    message = _Msg(
        _content("data:image/png;base64,AAAA", "data:image/png;base64,BBBB"),
        [_entry(3100, QWEN3.family)],
    )
    assert ImagePricer(QWEN3).tokens(message) == 2 * UNKNOWN_FAMILY_TOKENS


def test_a_message_without_images_costs_nothing_here():
    assert ImagePricer(QWEN3).tokens(_Msg("text only")) == 0
    assert ImagePricer(QWEN3).tokens(_Msg(_content(), [])) == 0


def test_the_bound_is_the_measured_cost_else_the_correction_ceiling_of_the_formula():
    measured = _Msg(_content("data:image/png;base64,AAAA"), [_entry(3100, QWEN3.family)])
    formula = _Msg(
        _content("data:image/png;base64,AAAA"), [_entry(2914, QWEN3.family, measured=False)]
    )
    assert ImagePricer(QWEN3).bound_tokens(measured) == 3100
    assert ImagePricer(QWEN3).bound_tokens(formula) == CORRECTION_CEILING * 2914


# ===================== the text ratio (N6) and the attribution =====================


def test_the_text_ratio_takes_the_stored_image_costs_out_of_both_sides():
    # 3 images known at 2900 each, estimated 85 each by chars/4.
    ratio = text_ratio(10_000, 1_255, image_est=3 * 85, image_real=3 * 2_900)
    assert ratio == pytest.approx((10_000 - 8_700) / (1_255 - 255))


def test_the_text_ratio_also_takes_the_kb_block_out():
    ratio = text_ratio(5_000, 2_000, image_est=85, image_real=2_900, kb_est=500, kb_real=600)
    assert ratio == pytest.approx((5_000 - 2_900 - 600) / (2_000 - 85 - 500))


def test_an_unmeasurable_text_share_has_no_ratio():
    assert text_ratio(2_000, 100, image_est=100, image_real=1_000) is None
    assert text_ratio(2_000, 500, image_est=85, image_real=2_500) is None


def test_the_image_share_goes_to_the_new_images_in_proportion_to_their_formula():
    share = attribute_image_share(
        10_000, text_tokens=1_000, known_tokens=3_000, formulas=[2_000, 1_000]
    )
    # 6,000 tokens left, split 2:1.
    assert share == [4_000, 2_000]


def test_the_image_share_is_bounded_to_half_and_twice_the_formula():
    assert attribute_image_share(100_000, text_tokens=0, known_tokens=0, formulas=[1_000]) == [
        CORRECTION_CEILING * 1_000
    ]
    assert attribute_image_share(1_000, text_tokens=1_500, known_tokens=0, formulas=[1_000]) == [
        CORRECTION_FLOOR * 1_000
    ]


def test_the_stamp_names_the_new_images_and_sums_the_known_ones():
    known = _Msg(_content("data:image/png;base64,AAAA"), [_entry(3100, QWEN3.family)], msg_id="h1")
    new = _Msg(
        _content("data:image/png;base64,BBBB"),
        [_entry(2914, QWEN3.family, measured=False)],
        msg_id="h2",
    )
    stamp = request_image_stamp([known, new], ImagePricer(QWEN3))
    assert stamp[image_costs.REQUEST_IMAGE_EST_KEY] == 2 * ESTIMATOR_IMAGE_TOKENS
    assert stamp[image_costs.REQUEST_IMAGE_REAL_KEY] == 3100
    assert stamp[image_costs.REQUEST_NEW_IMAGES_KEY] == [["h2", 0, 2914]]


def test_a_request_whose_images_are_all_known_names_none_new():
    known = _Msg(_content("data:image/png;base64,AAAA"), [_entry(3100, QWEN3.family)])
    stamp = request_image_stamp([known], ImagePricer(QWEN3))
    assert image_costs.REQUEST_NEW_IMAGES_KEY not in stamp
    assert stamp[image_costs.REQUEST_IMAGE_REAL_KEY] == 3100


def test_a_request_without_images_stamps_nothing():
    assert request_image_stamp([_Msg("hi")], ImagePricer(QWEN3)) == {}


def test_the_corrections_of_a_request_with_a_new_image():
    stamp = {
        image_costs.REQUEST_IMAGE_EST_KEY: 85,
        image_costs.REQUEST_IMAGE_REAL_KEY: 0,
        image_costs.REQUEST_NEW_IMAGES_KEY: [["h2", 0, 2914]],
    }
    # 1,000 estimated text tokens at r = 1.1 -> 1,100; the image took the rest.
    assert image_corrections(stamp, 4_200, 1.1, est=1_085) == [("h2", 0, 3_100)]


def test_a_correction_under_another_family_rewrites_every_entry_for_the_loaded_one():
    from src.agents.image_costs import corrected_entries

    message = _Msg(
        _content("data:image/png;base64,AAAA", "data:image/png;base64,BBBB"),
        [_entry(256, GEMMA3.family), _entry(256, GEMMA3.family)],
    )
    entries = corrected_entries(message, {1: 3_000}, QWEN3)
    assert [e["family"] for e in entries] == [QWEN3.family, QWEN3.family]
    assert [(e["n"], e["measured"]) for e in entries] == [(2914, False), (3_000, True)]


def test_two_unknown_models_never_share_a_measured_cost():
    """A conversation that moves from one unknown model to another: the cost
    the first one measured is recomputed (and measured again) under the
    second."""
    phi = rule_from_hf_configs({"model_type": "phi3_v"}, None, None)
    llava = rule_from_hf_configs({"model_type": "llava_next"}, None, None)
    message = _Msg(
        _content("data:image/png;base64,AAAA"),
        [_entry(4_000, phi.family)],
        msg_id="h1",
    )
    assert ImagePricer(phi).tokens(message) == 4_000
    (cost,) = ImagePricer(llava).costs(message)
    assert (cost.n, cost.measured) == (UNKNOWN_FAMILY_TOKENS, False)
    stamp = request_image_stamp([message], ImagePricer(llava))
    assert stamp[image_costs.REQUEST_NEW_IMAGES_KEY] == [["h1", 0, UNKNOWN_FAMILY_TOKENS]]


def test_the_encoder_patches_follow_the_bound_of_each_image():
    """Patches, not output tokens: a Gemma 3 image is 4,096 patches pooled
    into 256 tokens. A measured image scales its formula's patches by its
    measured count; an unmeasured one is bounded at twice its formula."""
    measured = _Msg(_content("data:image/png;base64,AAAA"), [_entry(256, GEMMA3.family)])
    unmeasured = _Msg(
        _content("data:image/png;base64,AAAA"), [_entry(2914, QWEN3.family, measured=False)]
    )
    assert ImagePricer(GEMMA3).encoder_patches(measured) == [4096]
    assert ImagePricer(QWEN3).encoder_patches(unmeasured) == [2 * 2914 * 4]


def test_the_pure_module_loads_no_langchain():
    import subprocess
    import sys

    code = (
        "import sys; import src.agents.image_costs; "
        "print(sorted(m for m in sys.modules if m.startswith('langchain')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"
