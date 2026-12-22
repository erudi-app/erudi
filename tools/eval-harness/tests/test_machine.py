import ctypes


from erudi_eval import machine

PAGE = 16384


def test_vm_statistics64_layout_matches_the_kernel_header():
    assert ctypes.sizeof(machine.VmStatistics64) == 152
    assert machine.HOST_VM_INFO64_COUNT == 38
    assert machine.VmStatistics64.compressor_page_count.offset == 128
    assert machine.VmStatistics64.total_uncompressed_pages_in_compressor.offset == 144


def test_vm_statistics64_from_bytes_and_activity_monitor_derivation():
    s = machine.VmStatistics64(
        free_count=178307,
        active_count=235051,
        inactive_count=223608,
        wire_count=235015,
        pageins=64031988,
        pageouts=784198,
        faults=2506845818,
        purgeable_count=6566,
        speculative_count=11304,
        decompressions=233396114,
        compressions=274018393,
        swapins=19530223,
        swapouts=22773811,
        compressor_page_count=125587,
        external_page_count=182909,
        internal_page_count=287054,
        total_uncompressed_pages_in_compressor=1555165,
    )
    raw = bytes(s)  # what host_statistics64 writes into the buffer
    parsed = machine.vm_struct_to_dict(machine.VmStatistics64.from_buffer_copy(raw))
    assert parsed["compressor_page_count"] == 125587 and parsed["swapouts"] == 22773811
    d = machine.derive_mac_memory(parsed, PAGE)
    assert d["app_memory_bytes"] == (287054 - 6566) * PAGE
    assert d["wired_bytes"] == 235015 * PAGE
    assert d["compressed_bytes"] == 125587 * PAGE
    assert d["cached_files_bytes"] == (182909 + 6566) * PAGE
    assert (
        d["memory_used_bytes"] == d["app_memory_bytes"] + d["wired_bytes"] + d["compressed_bytes"]
    )


def test_counter_rates_and_reset():
    assert machine.counter_rates(None, {"swapouts": 10}, 1.0) == {"swapouts": None}
    rates = machine.counter_rates(
        {"swapouts": 100, "pageins": 50}, {"swapouts": 160, "pageins": 40}, 2.0
    )
    assert rates == {
        "swapouts": 30.0,
        "pageins": None,
    }  # a counter that went backwards gives no rate
    assert machine.counter_rates({"x": 1}, {"x": 5}, 0.0) == {"x": None}


def test_parsers_linux_and_pmset():
    meminfo = "MemTotal:       16000000 kB\nMemAvailable:    8000000 kB\nCached:  1000 kB\nSwapTotal: 2048 kB\nSwapFree: 1024 kB\nBuffers: 5 kB\n"
    assert machine.parse_meminfo(meminfo) == {
        "MemTotal": 16000000 * 1024,
        "MemAvailable": 8000000 * 1024,
        "Cached": 1024000,
        "SwapTotal": 2048 * 1024,
        "SwapFree": 1024 * 1024,
    }
    assert machine.parse_vmstat_counters(
        "nr_free_pages 12\npswpin 7\npswpout 9\npgmajfault 3\n"
    ) == {"pswpin": 7, "pswpout": 9, "pgmajfault": 3}
    psi = machine.parse_psi(
        "some avg10=1.50 avg60=0.20 avg300=0.00 total=1\nfull avg10=0.10 avg60=0.00 avg300=0.00 total=0\n"
    )
    assert psi == {
        "some": {"avg10": 1.5, "avg60": 0.2, "avg300": 0.0},
        "full": {"avg10": 0.1, "avg60": 0.0, "avg300": 0.0},
    }
    therm = "Note: No thermal warning level has been recorded\nNote: No performance warning level has been recorded\nNote: No CPU power status has been recorded\n"
    assert machine.parse_pmset_therm(therm) == {
        "thermal_warning_level": "none recorded",
        "performance_warning_level": "none recorded",
    }
    assert machine.parse_pmset_therm("CPU_Scheduler_Limit = 100\nCPU_Speed_Limit = 80\n") == {
        "cpu_scheduler_limit": 100,
        "cpu_speed_limit": 80,
    }
    batt = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=21889123)\t18%; discharging; 1:12 remaining present: true\n"
    assert machine.parse_pmset_batt(batt) == {
        "power_source": "Battery Power",
        "battery_percent": 18,
        "battery_state": "discharging",
    }
    assert machine.parse_pmset_settings(" displaysleep         10\n lowpowermode         1\n") == {
        "low_power_mode": True
    }


def test_vm_stat_fallback_parser():
    text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages wired down:  100.\nPages occupied by compressor:  10.\n"
    assert machine.parse_vm_stat(text) == {"wired_bytes": 1638400, "compressed_bytes": 163840}
