"""The detectors behind R6, R7 and R8: language, loop and broken encoding."""

import pytest

from tests.quality.engine import detect_language, find_loop, find_encoding_defect

SENTENCES = {
    "en": "The contract can be ended with a notice of ninety days, and the client has to write to us.",
    "fr": "Le contrat peut être résilié avec un préavis de quatre-vingt-dix jours, et le client doit nous écrire.",
    "es": "El contrato se puede terminar con un preaviso de noventa días, y el cliente tiene que escribirnos.",
    "de": "Der Vertrag kann mit einer Frist von neunzig Tagen gekündigt werden, und der Kunde muss uns schreiben.",
    "it": "Il contratto può essere risolto con un preavviso di novanta giorni, e il cliente deve scriverci.",
    "pt": "O contrato pode ser rescindido com um aviso prévio de noventa dias, e o cliente tem que nos escrever.",
    "zh": "合同可以提前九十天通知终止，客户需要给我们写信。",
    "ja": "契約は九十日前の通知で解約できます。お客様は書面で連絡する必要があります。",
    "ko": "계약은 구십 일 전에 통지하면 해지할 수 있으며 고객은 서면으로 알려야 합니다.",
}


@pytest.mark.unit
@pytest.mark.parametrize("lang", sorted(SENTENCES))
def test_detects_each_language(lang):
    assert detect_language(SENTENCES[lang]) == lang


@pytest.mark.unit
@pytest.mark.parametrize("text", ["", "Oui.", "42", "```python\nprint('hello world')\n```"])
def test_too_little_text_is_unknown(text):
    assert detect_language(text) is None


@pytest.mark.unit
def test_code_and_links_do_not_vote():
    text = (
        "Voici la commande à lancer :\n```\nfor each file in the list do the thing\n```\n"
        "La documentation est sur https://example.com/the/docs/of/the/tool et `the --help flag`."
    )
    assert detect_language(text) == "fr"


@pytest.mark.unit
def test_a_loop_is_a_unit_repeated_back_to_back():
    assert find_loop("Paris. " + "I hope this helps you. " * 4) is not None
    assert find_loop("very " * 20) is not None
    assert find_loop("好的" * 20) is not None


@pytest.mark.unit
def test_repetition_below_the_thresholds_is_no_loop():
    assert find_loop("I hope this helps you. I hope this helps you.") is None
    assert find_loop("very very very good") is None
    assert find_loop("Step one: open it. Step two: read it. Step three: close it.") is None
    assert find_loop("") is None


@pytest.mark.unit
def test_loop_report_names_the_repeated_unit():
    found = find_loop("Paris. " + "I hope this helps you. " * 4)
    assert "hope this helps" in found


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    ["L'Ã©tÃ©", "câ€™est", "Paris \ufffd", "bell\x07", "Â\xa0prix", "nul\x00"],
)
def test_encoding_defects_are_found(text):
    assert find_encoding_defect(text) is not None


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    ["L'été à Noël", "SÃO PAULO", "tab\tand\nnewline\r\n", "中文和emoji 🎉", "Ångström"],
)
def test_clean_text_has_no_encoding_defect(text):
    assert find_encoding_defect(text) is None


@pytest.mark.unit
def test_code_blocks_are_not_loops():
    code = "```python\n" + "print(row)\n" * 30 + "```"
    assert find_loop("Here is the loop you asked for:\n" + code + "\nIt prints each row.") is None
    assert find_loop("Run `ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok` then stop.") is None
