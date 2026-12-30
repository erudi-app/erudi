"""``src/core/secret_store.py``: secrets in the system's credential store, never elsewhere."""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import keyring.errors
import pytest

from src.core import build_flags, secret_store
from src.core.exceptions import (
    ConfigurationException,
    SecretStoreException,
    SecretStoreUnavailableException,
)

pytestmark = pytest.mark.unit

_SRC = Path(__file__).resolve().parents[1] / "src"
_SECRET = "sk-the-secret-value"


@pytest.fixture
def root(monkeypatch, tmp_path):
    """The data root of the instance; calling it switches to another one."""

    def switch(name: str) -> Path:
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        monkeypatch.setattr(
            secret_store, "get_runtime_paths", lambda: SimpleNamespace(data_dir=folder)
        )
        return folder

    switch("data")
    return switch


@pytest.fixture
def store(root, memory_keyring):
    return memory_keyring


class TestValues:
    @pytest.mark.parametrize(
        "value",
        ["", _SECRET, "a:b:c", "x" * 600, "y" * 601, "z" * 5000, "clé 🔑" * 700],
        ids=["empty", "short", "colons", "one-part", "two-parts", "long", "unicode"],
    )
    async def test_a_secret_comes_back_as_it_was_stored(self, store, value):
        await secret_store.set("providers/one", value)
        assert await secret_store.get("providers/one") == value

    async def test_an_unknown_secret_is_none(self, store):
        assert await secret_store.get("providers/none") is None

    async def test_no_entry_exceeds_what_windows_accepts(self, store):
        await secret_store.set("mcp/one", "🔑" * 3000)
        assert len(store.entries) > 1
        assert all(len(v.encode("utf-16-le")) <= 2560 for v in store.entries.values())

    async def test_replacing_a_secret_leaves_none_of_its_old_parts(self, store, root):
        await secret_store.set("mcp/one", "a" * 3000)
        await secret_store.set("mcp/one", "b" * 1500)
        assert await secret_store.get("mcp/one") == "b" * 1500
        assert not any("a" * 10 in value for value in store.entries.values())
        await secret_store.set("mcp/one", "short")
        assert len(store.entries) == 1

    async def test_a_failed_replacement_keeps_the_old_secret(self, store):
        await secret_store.set("mcp/one", "a" * 3000)
        store.fail["set"] = keyring.errors.PasswordSetError("no")
        with pytest.raises(SecretStoreException):
            await secret_store.set("mcp/one", "b" * 3000)
        store.fail.clear()
        assert await secret_store.get("mcp/one") == "a" * 3000

    async def test_concurrent_writes_each_leave_a_whole_secret(self, store):
        values = [str(i) * 2000 for i in range(8)]
        await asyncio.gather(*(secret_store.set("mcp/one", value) for value in values))
        assert await secret_store.get("mcp/one") in values

    @pytest.mark.parametrize("name", ["", "/x", "a b", "é", "a#1", "x" * 121])
    async def test_a_name_outside_the_allowed_characters_is_refused(self, store, name):
        with pytest.raises(ValueError):
            await secret_store.set(name, _SECRET)


class TestDeletion:
    async def test_delete_removes_every_part(self, store, root):
        await secret_store.set("mcp/one", "a" * 3000)
        await secret_store.delete("mcp/one")
        assert store.entries == {}
        assert await secret_store.get("mcp/one") is None

    async def test_deleting_what_is_not_there_does_nothing(self, store):
        await secret_store.delete("mcp/none")

    async def test_delete_does_not_touch_a_longer_name(self, store):
        await secret_store.set("mcp/one", "a" * 3000)
        await secret_store.set("mcp/one-more", "b" * 3000)
        await secret_store.delete("mcp/one")
        assert await secret_store.get("mcp/one-more") == "b" * 3000

    async def test_delete_all_removes_this_data_roots_secrets_only(self, store, root):
        await secret_store.set("mcp/one", "ours")
        await secret_store.set("providers/two", "p" * 3000)
        root("other")
        await secret_store.set("mcp/one", "theirs")
        root("data")
        await secret_store.delete_all()
        assert await secret_store.get("mcp/one") is None
        assert await secret_store.get("providers/two") is None
        root("other")
        assert await secret_store.get("mcp/one") == "theirs"
        assert len(store.entries) == 1

    async def test_delete_all_removes_what_an_interrupted_write_left(self, store, root):
        real_set = store.set_password

        def head_fails(service, username, password):
            if "#" not in service:
                raise keyring.errors.PasswordSetError("no")
            real_set(service, username, password)

        store.set_password = head_fails
        with pytest.raises(SecretStoreException):
            await secret_store.set("mcp/one", "a" * 3000)
        assert store.entries
        await secret_store.delete_all()
        assert store.entries == {}

    async def test_delete_all_reports_a_failure_and_can_be_called_again(self, store):
        await secret_store.set("mcp/one", _SECRET)
        store.fail["delete"] = keyring.errors.KeyringLocked("no")
        with pytest.raises(SecretStoreException) as raised:
            await secret_store.delete_all()
        assert raised.value.erudi_code == "SECRET_STORE_LOCKED"
        store.fail.clear()
        await secret_store.delete_all()
        assert store.entries == {}

    async def test_delete_all_without_a_secret_never_asks_the_store(self, root):
        # `_no_system_keyring` fails the test if it does.
        await secret_store.delete_all()


class TestWhatIsWrittenElsewhere:
    async def test_the_data_folder_holds_names_only(self, store, root):
        await secret_store.set("mcp/one", _SECRET * 100)
        (path,) = root("data").iterdir()
        assert _SECRET not in path.read_text(encoding="utf-8")
        assert "mcp/one" in json.loads(path.read_text(encoding="utf-8"))
        await secret_store.delete("mcp/one")
        assert list(root("data").iterdir()) == []

    @pytest.mark.parametrize("operation", ["get", "set", "delete"])
    async def test_a_failure_never_carries_the_secret(self, store, operation, caplog):
        await secret_store.set("mcp/one", _SECRET)
        store.fail[operation] = RuntimeError(f"cannot handle {_SECRET}")
        call = {
            "get": lambda: secret_store.get("mcp/one"),
            "set": lambda: secret_store.set("mcp/one", _SECRET),
            "delete": lambda: secret_store.delete("mcp/one"),
        }[operation]
        with caplog.at_level(logging.DEBUG):
            with pytest.raises(SecretStoreException) as raised:
                await call()
            logging.getLogger("erudi").error("failed", exc_info=raised.value)
        assert raised.value.erudi_code == "SECRET_STORE_ERROR"
        assert _SECRET not in caplog.text
        assert _SECRET not in f"{raised.value!r}{raised.value.message}{raised.value.trace}"


class TestAvailability:
    async def test_a_system_without_a_store_says_so(self, root, monkeypatch):
        def none():
            raise SecretStoreUnavailableException()

        monkeypatch.setattr(secret_store, "_system_backend", none)
        assert await secret_store.available() is False
        with pytest.raises(SecretStoreUnavailableException) as raised:
            await secret_store.set("mcp/one", _SECRET)
        assert raised.value.erudi_code == "SECRET_STORE_UNAVAILABLE"
        assert raised.value.status_code == 409

    async def test_a_system_with_a_store(self, store):
        assert await secret_store.available() is True


class TestTheRealBackendChoice:
    """``_system_backend`` itself, its backend class replaced: no store is opened."""

    @pytest.fixture
    def choose(self, monkeypatch):
        # The guard of conftest.py replaced the function: take the source's own.
        namespace = dict(vars(secret_store))
        source = (_SRC / "core" / "secret_store.py").read_text(encoding="utf-8")
        (function,) = (
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name == "_system_backend"
        )
        exec(compile(ast.Module([function], []), "secret_store.py", "exec"), namespace)

        def choose(platform, module, cls, backend):
            monkeypatch.setattr(sys, "platform", platform)
            monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{cls: backend}))
            return namespace["_system_backend"]()

        return choose

    @pytest.mark.parametrize(
        ("platform", "module", "cls"),
        [
            ("darwin", "keyring.backends.macOS", "Keyring"),
            ("win32", "keyring.backends.Windows", "WinVaultKeyring"),
            ("linux", "keyring.backends.SecretService", "Keyring"),
        ],
    )
    def test_each_system_has_its_own(self, choose, platform, module, cls):
        class Store:
            priority = 5
            persist = "enterprise"

        chosen = choose(platform, module, cls, Store)
        assert type(chosen) is Store
        # A key does not roam to the other computers of a Windows domain.
        assert chosen.persist == ("local machine" if platform == "win32" else "enterprise")

    def test_no_secret_service_on_the_bus(self, choose):
        class Meta(type):
            @property
            def priority(cls):
                raise RuntimeError("The Secret Service daemon is neither running nor activatable")

        class Store(metaclass=Meta):
            pass

        with pytest.raises(SecretStoreUnavailableException):
            choose("linux", "keyring.backends.SecretService", "Keyring", Store)


class TestSeam:
    @pytest.fixture
    def armed(self, monkeypatch, tmp_path, root):
        path = tmp_path / "keyring.json"
        monkeypatch.setenv("ERUDI_DATA_ROOT", str(tmp_path))
        monkeypatch.setenv(build_flags.MOCK_KEYRING, str(path))
        return path

    async def test_armed_keeps_the_secrets_in_the_file(self, armed):
        await secret_store.set("mcp/one", _SECRET)
        assert _SECRET in armed.read_text(encoding="utf-8")
        assert await secret_store.get("mcp/one") == _SECRET
        await secret_store.delete_all()
        assert json.loads(armed.read_text(encoding="utf-8")) == {}

    async def test_a_relative_path_is_refused(self, armed, monkeypatch):
        monkeypatch.setenv(build_flags.MOCK_KEYRING, "keyring.json")
        with pytest.raises(ConfigurationException):
            await secret_store.get("mcp/one")

    async def test_lock_closed_takes_the_systems_store(self, armed, memory_keyring, monkeypatch):
        monkeypatch.setattr(secret_store, "smoke_build_enabled", lambda: False)
        await secret_store.set("mcp/one", _SECRET)
        assert not armed.exists()
        assert memory_keyring.entries

    async def test_without_a_data_root_the_seam_refuses(self, armed, memory_keyring, monkeypatch):
        monkeypatch.delenv("ERUDI_DATA_ROOT")
        await secret_store.set("mcp/one", _SECRET)
        assert not armed.exists()
        assert memory_keyring.entries


def test_only_the_secret_store_imports_keyring():
    # The guard of conftest.py holds one door: there must be no other.
    importers = set()
    for path in _SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            if any(name.split(".")[0] == "keyring" for name in names):
                importers.add(path.relative_to(_SRC).as_posix())
    assert importers == {"core/secret_store.py"}
