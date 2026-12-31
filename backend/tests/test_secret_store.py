"""``src/core/secret_store.py``: secrets in the system's credential store, never elsewhere."""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import stat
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
from src.core.secret_file import SecretFile

pytestmark = pytest.mark.unit
posix = pytest.mark.skipif(sys.platform == "win32", reason="the file is for Linux: POSIX rights")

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


@pytest.mark.parametrize("damage", ["", "{", "[]", '{"location": "system"}'])
async def test_a_damaged_list_of_names_hides_no_secret_and_promises_nothing(store, root, damage):
    await secret_store.set("a", "1")
    (root("data") / "secret_names.json").write_text(damage, encoding="utf-8")
    assert await secret_store.location() == "system"
    assert await secret_store.get("a") == "1"
    with pytest.raises(SecretStoreException):
        await secret_store.delete_all()
    await secret_store.set("b", "2")
    assert await secret_store.get("b") == "2"
    # A list started anew does not know "a": what it knows goes, and it says so again.
    for _ in range(2):
        with pytest.raises(SecretStoreException):
            await secret_store.delete_all()
    assert await secret_store.get("b") is None
    assert await secret_store.get("a") == "1"


@pytest.mark.parametrize("written_since", [True, False])
async def test_a_secret_no_list_names_any_more_is_deleted_by_its_name(store, root, written_since):
    await secret_store.set("a", "1" * 3000)
    (root("data") / "secret_names.json").write_text("{", encoding="utf-8")
    if written_since:
        await secret_store.set("b", "2")
    await secret_store.delete("a")
    assert len(store.entries) == written_since
    await secret_store.set("a", "z" * 3000)
    await secret_store.set("a", "4")
    assert not any("z" in value for value in store.entries.values())


class TestWhatIsWrittenElsewhere:
    async def test_the_data_folder_holds_names_only(self, store, root):
        await secret_store.set("mcp/one", _SECRET * 100)
        (path,) = root("data").iterdir()
        assert _SECRET not in path.read_text(encoding="utf-8")
        assert "mcp/one" in json.loads(path.read_text(encoding="utf-8"))["names"]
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


class TestLocation:
    """Which store is used, on each system, when one is there or not."""

    @pytest.fixture
    def service(self, root, memory_keyring, monkeypatch):
        """The Secret Service of a Linux session, which a test starts and stops."""
        monkeypatch.setattr(sys, "platform", "linux")
        state = SimpleNamespace(running=True, error=None, store=memory_keyring, root=root)

        def backend():
            if state.error is not None:
                raise state.error
            if not state.running:
                raise SecretStoreUnavailableException()
            return state.store

        monkeypatch.setattr(secret_store, "_system_backend", backend)
        return state

    @posix
    @pytest.mark.parametrize("platform", ["darwin", "win32"])
    async def test_macos_and_windows_never_use_the_file(self, service, platform, monkeypatch):
        monkeypatch.setattr(sys, "platform", platform)
        assert await secret_store.location() == "system"
        service.running = False
        with pytest.raises(SecretStoreUnavailableException) as raised:
            await secret_store.set("mcp/one", _SECRET)
        assert raised.value.erudi_code == "SECRET_STORE_UNAVAILABLE"
        assert raised.value.status_code == 409
        assert list(service.root("data").iterdir()) == []

    async def test_linux_with_a_secret_service(self, service):
        assert await secret_store.location() == "system"
        await secret_store.set("mcp/one", _SECRET)
        assert service.store.entries
        assert not (service.root("data") / "secrets.json").exists()

    @posix
    async def test_linux_without_one_keeps_them_in_the_users_own_file(self, service):
        service.running = False
        assert await secret_store.location() == "file"
        await secret_store.set("mcp/one", _SECRET * 100)
        assert await secret_store.get("mcp/one") == _SECRET * 100
        path = service.root("data") / "secrets.json"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        await secret_store.delete_all()
        assert list(service.root("data").iterdir()) == []

    @posix
    async def test_a_secret_service_that_appears_leaves_the_file_in_use(self, service):
        service.running = False
        await secret_store.set("mcp/one", "in the file")
        service.running = True
        assert await secret_store.location() == "file"
        assert await secret_store.get("mcp/one") == "in the file"
        await secret_store.set("mcp/two", "after")
        assert service.store.entries == {}
        # The last secret deleted, the next one goes to the Secret Service.
        await secret_store.delete_all()
        await secret_store.set("mcp/one", "again")
        assert await secret_store.location() == "system"
        assert service.store.entries

    async def test_a_secret_service_that_disappears_is_an_error(self, service):
        await secret_store.set("mcp/one", _SECRET)
        service.running = False
        for call in (
            secret_store.get("mcp/one"),
            secret_store.set("mcp/two", _SECRET),
            secret_store.delete_all(),
        ):
            with pytest.raises(SecretStoreUnavailableException):
                await call
        assert not (service.root("data") / "secrets.json").exists()
        service.running = True
        assert await secret_store.get("mcp/one") == _SECRET

    @pytest.mark.parametrize("locked", [True, False])
    async def test_one_that_refuses_never_sends_a_secret_to_the_file(self, service, locked):
        service.store.fail["set"] = (
            keyring.errors.KeyringLocked("no") if locked else RuntimeError("no")
        )
        with pytest.raises(SecretStoreException):
            await secret_store.set("mcp/one", _SECRET)
        service.error = SecretStoreException(trace="DBusErrorResponse")
        with pytest.raises(SecretStoreException):
            await secret_store.set("mcp/one", _SECRET)
        assert not (service.root("data") / "secrets.json").exists()


@posix
class TestTheFile:
    @pytest.fixture
    def file(self, tmp_path):
        return SecretFile(tmp_path / "secrets.json")

    def test_it_never_exists_with_wider_rights(self, file, tmp_path, monkeypatch):
        seen = []
        real_open, real_replace = os.open, os.replace

        def spy_open(path, flags, mode=0o777, **kwargs):
            descriptor = real_open(path, flags, mode, **kwargs)
            if flags & os.O_CREAT:
                seen.append(stat.S_IMODE(os.fstat(descriptor).st_mode))
            return descriptor

        def spy_replace(source, target):
            seen.append(stat.S_IMODE(os.stat(source).st_mode))
            real_replace(source, target)

        monkeypatch.setattr(os, "open", spy_open)
        monkeypatch.setattr(os, "replace", spy_replace)
        before = os.umask(0)
        try:
            file.set_password("one", "", _SECRET)
        finally:
            os.umask(before)
        assert seen == [0o600, 0o600]
        assert [p.name for p in tmp_path.iterdir()] == ["secrets.json"]

    def test_an_interrupted_write_keeps_the_old_file(self, file, tmp_path, monkeypatch):
        file.set_password("one", "", "old")
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", lambda *_a: (_ for _ in ()).throw(OSError("full")))
            with pytest.raises(OSError):
                file.set_password("one", "", "new")
        assert file.get_password("one", "") == "old"
        file.set_password("one", "", "new")
        assert file.get_password("one", "") == "new"
        assert [p.name for p in tmp_path.iterdir()] == ["secrets.json"]

    def test_a_symlink_is_refused_and_its_target_left_alone(self, file, tmp_path):
        target = tmp_path / "elsewhere.json"
        target.write_text("{}")
        (tmp_path / "secrets.json").symlink_to(target)
        for call in (
            lambda: file.get_password("one", ""),
            lambda: file.set_password("one", "", _SECRET),
        ):
            with pytest.raises(OSError):
                call()
        assert target.read_text() == "{}"
        assert (tmp_path / "secrets.json").is_symlink()

    def test_another_accounts_file_is_refused(self, file, tmp_path, monkeypatch):
        file.set_password("one", "", "theirs")
        theirs = os.getuid() + 1
        monkeypatch.setattr(os, "getuid", lambda: theirs)
        for call in (
            lambda: file.get_password("one", ""),
            lambda: file.set_password("one", "", _SECRET),
        ):
            with pytest.raises(PermissionError):
                call()
        assert _SECRET not in (tmp_path / "secrets.json").read_text()

    def test_wider_rights_are_narrowed(self, file, tmp_path):
        file.set_password("one", "", _SECRET)
        (tmp_path / "secrets.json").chmod(0o644)
        assert file.get_password("one", "") == _SECRET
        assert stat.S_IMODE((tmp_path / "secrets.json").stat().st_mode) == 0o600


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

    def test_a_session_bus_that_fails_is_not_the_absence_of_a_store(self, choose):
        class Meta(type):
            @property
            def priority(cls):
                raise ConnectionResetError("the bus went away")

        class Store(metaclass=Meta):
            pass

        with pytest.raises(SecretStoreException):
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
    # The probe of a frozen build imports a backend and calls none.
    assert importers == {"core/secret_store.py", "mcp_client/probe.py"}
