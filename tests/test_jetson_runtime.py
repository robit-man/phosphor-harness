import pytest

from scripts.jetson_runtime import GPU, select_runtime


@pytest.mark.parametrize(("release", "driver", "arch", "python_version", "source"), [
    ("36.3.0", 12020, (8, 7), (3, 10), "v60"),
    ("36.4.4", 12060, (8, 7), (3, 10), "v61"),
    ("36.5.2", 12060, (8, 7), (3, 10), "v61"),
    ("38.2.1", 13000, (10, 1), (3, 12), "cu130"),
    ("39.2.1", 13020, (8, 7), (3, 12), "cu130"),
    ("39.2.2", 13020, (8, 7), (3, 12), "cu130"),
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
