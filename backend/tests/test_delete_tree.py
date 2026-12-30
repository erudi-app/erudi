"""``src.utils.delete_tree``: a folder of Erudi's own goes whole, whatever is
locked in it, and no other name of a file changes."""

from __future__ import annotations

import os
import shutil
import stat

import pytest

from src.utils.delete_tree import delete_tree

pytestmark = pytest.mark.unit


def test_read_only_files_and_folders_go_and_another_name_keeps_its_mode(tmp_path):
    tree, elsewhere = tmp_path / "tree", tmp_path / "the-user-s.txt"
    (tree / "d" / "e").mkdir(parents=True)
    elsewhere.write_text("mine")
    os.link(elsewhere, tree / "d" / "e" / "link.txt")
    os.chmod(elsewhere, 0o444)
    before = os.stat(elsewhere)
    for folder in (tree / "d" / "e", tree / "d", tree):
        os.chmod(folder, 0o555)

    delete_tree(tree)

    assert not tree.exists()
    after = os.stat(elsewhere)
    assert elsewhere.read_text() == "mine" and after.st_nlink == 1
    assert (after.st_mode, after.st_mtime_ns) == (before.st_mode, before.st_mtime_ns)


def test_a_link_goes_never_what_it_leads_to(tmp_path):
    tree, outside = tmp_path / "tree", tmp_path / "outside"
    tree.mkdir()
    outside.mkdir()
    (outside / "f.txt").write_text("mine")
    os.chmod(outside / "f.txt", 0o444)
    (tree / "door").symlink_to(outside, target_is_directory=True)
    (tree / "d").mkdir()
    (tree / "d" / "x").write_text("x")
    os.chmod(tree / "d", 0o555)
    before = stat.S_IMODE(os.stat(outside).st_mode)

    delete_tree(tree)

    assert not tree.exists() and (outside / "f.txt").read_text() == "mine"
    assert stat.S_IMODE(os.stat(outside).st_mode) == before


def test_what_cannot_be_deleted_is_said_or_left_as_asked(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    tree.mkdir()

    def refused(path, onexc):
        onexc(os.rmdir, str(path), OSError(5, "held (simulated)"))

    monkeypatch.setattr(shutil, "rmtree", refused)
    delete_tree(tree, ignore_errors=True)
    with pytest.raises(OSError, match="held"):
        delete_tree(tree)


def test_a_link_given_as_the_folder_goes_alone(tmp_path):
    mine = tmp_path / "mine"
    (mine / "sub").mkdir(parents=True)
    (mine / "sub" / "f.txt").write_text("mine")
    os.chmod(mine / "sub", 0o500)
    link = tmp_path / "link"
    link.symlink_to(mine, target_is_directory=True)
    before = stat.S_IMODE(os.stat(mine / "sub").st_mode)

    delete_tree(link)

    assert not os.path.lexists(link)
    assert (mine / "sub" / "f.txt").read_text() == "mine"
    assert stat.S_IMODE(os.stat(mine / "sub").st_mode) == before
    os.chmod(mine / "sub", 0o700)
