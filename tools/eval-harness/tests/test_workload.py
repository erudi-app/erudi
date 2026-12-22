from pathlib import Path


from erudi_eval import workload

HARNESS = Path(__file__).resolve().parent.parent


def shipped_examples():
    """The files that go to the repository; local-*.json belong to a machine and are gitignored."""
    return [p for p in (HARNESS / "workloads").glob("*.json") if not p.name.startswith("local-")]


def test_shipped_workload_files_load():
    names = sorted(p.name for p in shipped_examples())
    assert names == [
        "clean-mac.json",
        "clean-windows.json",
        "nominal-mac.json",
        "nominal-windows.json",
    ]
    for p in shipped_examples():
        wl = workload.load_workload(p)
        assert wl.profile in ("clean", "nominal") and wl.groups
    nominal = workload.load_workload(HARNESS / "workloads" / "nominal-mac.json")
    groups = {g.name: g for g in nominal.groups}
    assert (
        groups["coding_agent_cli"].expected_count is None
    )  # the shipped file is an example: counts belong to a local copy
    assert (
        "<" in groups["coding_agent_cli"].raw_rules["exe_contains"][0]
    )  # a placeholder, not a real path
    # On a machine that has a local file the default resolves to it; otherwise to the shipped example.
    assert workload.default_workload_path(HARNESS, "nominal", "darwin").name in (
        "local-nominal-mac.json",
        "nominal-mac.json",
    )
    assert workload.default_workload_path(HARNESS, "stress", "darwin") is None
