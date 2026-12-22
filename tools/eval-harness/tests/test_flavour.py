from pathlib import Path

import pytest

from erudi_eval import flavour

HARNESS = Path(__file__).resolve().parent.parent


def test_every_shipped_flavour_loads_and_is_consistent():
    names = sorted(p.stem for p in (HARNESS / "flavours").glob("*.json"))
    assert names == ["linux-cpu", "linux-cuda", "mac-mlx", "win-cpu", "win-cuda"]
    for name in names:
        f = flavour.load(HARNESS, name)
        assert f.name == name and f.os in ("darwin", "windows", "linux")
        assert f.backend_type in ("mlx", "cuda", "cpu") and f.default_model_link
        assert f.per_process_gpu_memory in ("nvml", "unified", "none")
        if f.backend_type == "mlx":
            assert f.inference_role == "mlx_child" and f.per_process_gpu_memory == "unified"
        else:
            assert (
                f.inference_role == "llama_server"
                and "llama-server" in f.inference_process["executable_basenames"][0]
            )
    assert flavour.load(HARNESS, "mac-mlx").default_model_link.endswith("MLX-4bit")
    assert flavour.load(HARNESS, "win-cuda").default_model_link.endswith("GGUF")
    assert "ngl" in flavour.load(HARNESS, "win-cuda").extra_checks
    assert flavour.load(HARNESS, "win-cpu").extra_checks == ["threads", "ngl_zero"]
    with pytest.raises(ValueError, match="unknown flavour"):
        flavour.load(HARNESS, "mac-cuda")
