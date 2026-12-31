"""The providers' keys (``src.cloud.keys``)."""

import pytest

from src.cloud import keys
from src.cloud.failures import KEY_UNAVAILABLE
from src.core.exceptions import CloudCallException

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _nothing_read(monkeypatch):
    monkeypatch.setattr(keys, "_read", {})


async def test_a_key_is_read_from_the_store_once(memory_keyring, monkeypatch):
    await keys.save("providers/a", "sk-abc")
    monkeypatch.setattr(keys, "_read", {})
    assert await keys.read("providers/a") == "sk-abc"
    memory_keyring.fail["get"] = RuntimeError("asked twice")
    assert await keys.read("providers/a") == "sk-abc"


async def test_a_provider_without_a_key_reaches_no_store():
    assert await keys.read(None) is None


async def test_a_forgotten_key_is_gone_from_the_store_and_from_memory(memory_keyring):
    await keys.save("providers/a", "sk-abc")
    await keys.forget("providers/a")
    assert memory_keyring.entries == {}
    with pytest.raises(CloudCallException) as missing:
        await keys.read("providers/a")
    assert missing.value.kind == KEY_UNAVAILABLE


async def test_a_store_that_fails_is_said_without_its_own_words(memory_keyring):
    memory_keyring.fail["get"] = RuntimeError("sk-abc is locked")
    with pytest.raises(CloudCallException) as failed:
        await keys.read("providers/a")
    assert failed.value.kind == KEY_UNAVAILABLE
    assert "sk-abc" not in failed.value.message


@pytest.mark.parametrize(
    "key, valid",
    [
        ("sk-abc", True),
        ("", False),
        ("sk abc", False),
        ("sk\r\nX: 1", False),
        ("clé", False),
        ("a" * 5000, False),
    ],
)
def test_what_can_be_a_key(key, valid):
    assert keys.is_valid(key) is valid


@pytest.mark.parametrize(
    "key, shown",
    [
        ("sk-ant-abcdefghijklmnop9c1e", "sk-ant-...9c1e"),
        ("sk-abcdefghijklmnop4f2a", "sk-...4f2a"),
        ("abcdefghijklmnopqrst", "...qrst"),
        ("short-key", "..."),
    ],
)
def test_what_a_screen_shows_of_it(key, shown):
    assert keys.shown(key) == shown
