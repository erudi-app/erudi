from erudi_eval.gpu import parse_smi_apps, parse_smi_gpus


# System-wide readers and their parsers are tested in test_machine.py.


def test_parse_nvidia_smi():
    gpus = parse_smi_gpus("0, NVIDIA GeForce RTX 4070, 12282, 3100, 17, 560.94\n")
    assert gpus == [
        {
            "index": 0,
            "name": "NVIDIA GeForce RTX 4070",
            "total_mb": 12282.0,
            "used_mb": 3100.0,
            "util_pct": 17.0,
            "driver": "560.94",
        }
    ]
    apps = parse_smi_apps("4242, 2900\n5151, [N/A]\n")
    assert apps == {4242: 2900.0, 5151: None}
