import sys
from types import SimpleNamespace

import pytest

from scripts.jetson_runtime import GPU, ORIN_CUDA_132_TORCH, select_runtime, verify_torch


@pytest.mark.parametrize(("release", "driver", "arch", "python_version", "source"), [
    ("36.3.0", 12020, (8, 7), (3, 10), "v60"),
    ("36.4.4", 12060, (8, 7), (3, 10), "v61"),
    ("36.5.2", 12060, (8, 7), (3, 10), "v61"),
    ("38.2.1", 13000, (10, 1), (3, 12), "cu130"),
    ("39.2.1", 13020, (8, 7), (3, 12), "cu132"),
    ("39.2.2", 13020, (8, 7), (3, 12), "cu132"),
    ("39.2.2", 13020, (8, 7), (3, 11), "cu132"),
    ("39.2.2", 13000, (8, 7), (3, 12), "system"),
    ("39.2.2", 13020, (11, 0), (3, 12), "cu130"),
    ("unknown", 13020, (10, 1), (3, 11), "cu130"),
    ("36.4.4", 12060, (8, 7), (3, 12), "cu126"),
    ("unknown", 12080, (8, 7), (3, 11), "cu126"),
    ("unknown", 12040, (8, 7), (3, 11), "system"),
    ("unknown", 12080, (10, 1), (3, 12), "system"),
])
def test_jetson_runtime_selection(release, driver, arch, python_version, source):
    assert select_runtime(release, GPU(driver, *arch, True), python_version, (2, 39)).source == source


def test_jetson_runtime_rejects_discrete_and_older_incompatible_devices():
    with pytest.raises(ValueError, match="integrated GPU"):
        select_runtime("39.2.2", GPU(13020, 9, 0, False), (3, 12), (2, 39))
    with pytest.raises(ValueError, match="compute capability 8.0"):
        select_runtime("35.5.0", GPU(11040, 7, 2, True), (3, 10), (2, 31))
    assert select_runtime("39.2.2", GPU(13020, 8, 7, True), (3, 12), (2, 27)).source == "system"


def test_orin_reports_pinned_cuda_132_build():
    runtime = select_runtime("39.2.1", GPU(13020, 8, 7, True), (3, 12), (2, 39))
    assert runtime.wheel == ORIN_CUDA_132_TORCH


def test_gpu_discovery_alone_cannot_qualify_a_build_missing_device_kernels(monkeypatch):
    def rejected_kernel(*args, **kwargs):
        raise RuntimeError("no kernel image is available for execution on the device")

    torch = SimpleNamespace(
        version=SimpleNamespace(cuda="13.0"),
        __version__="2.11.0+cu130",
        cuda=SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 1,
            get_device_capability=lambda _: (8, 7), get_arch_list=lambda: ["sm_80", "sm_90"],
        ),
        ones=rejected_kernel, float16=object(),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    with pytest.raises(RuntimeError, match=r"PyTorch 2\.11\.0\+cu130 cannot execute on SM 8\.7.*sm_80, sm_90"):
        verify_torch("8.7")
