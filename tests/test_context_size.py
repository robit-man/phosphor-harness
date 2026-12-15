import unittest

from scripts.context_size import MIB, ModelMemory, available_host_bytes, desktop_plans, jetson_plans, select_orin_context


class ContextSizingTests(unittest.TestCase):
    def test_automatic_orin_context_respects_memory_thresholds(self):
        for available, expected in (
            (17_000_000, 8_192), (21_499_999, 8_192), (21_500_000, 16_384),
            (23_499_999, 16_384), (23_500_000, 32_768), (49_000_000, 32_768),
        ):
            with self.subTest(available=available):
                self.assertEqual(select_orin_context(available), expected)


def test_desktop_context_can_place_cache_in_host_memory():
    model = ModelMemory(6900 * MIB, 1600 * MIB, 69_632, 262_144)
    assert desktop_plans(13_400 * MIB, 8400 * MIB, model)[0] == (65_536, "host-kv")
    assert desktop_plans(13_400 * MIB, 24_000 * MIB, model)[0] == (65_536, "gpu")
    assert desktop_plans(1300 * MIB, 2000 * MIB, model) == []


def test_desktop_context_checks_the_training_window():
    model = ModelMemory(5000 * MIB, 800 * MIB, 32768, 16_384)
    assert desktop_plans(26_000 * MIB, 16_000 * MIB, model)[0] == (16_384, "gpu")


def test_host_memory_respects_a_parent_cgroup_limit(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 16000000 kB\n")
    membership = tmp_path / "membership"
    membership.write_text("0::/parent/child\n")
    parent = tmp_path / "groups" / "parent"
    child = parent / "child"
    child.mkdir(parents=True)
    (child / "memory.max").write_text("max\n")
    (parent / "memory.max").write_text(str(4096 * MIB))
    (parent / "memory.current").write_text(str(3100 * MIB))
    assert available_host_bytes(meminfo, membership, tmp_path / "groups") == 996 * MIB
    (parent / "memory.stat").write_text(f"anon {2600 * MIB}\ninactive_file {500 * MIB}\n")
    assert available_host_bytes(meminfo, membership, tmp_path / "groups") == 1496 * MIB


def test_jetson_context_respects_one_shared_memory_budget_and_keeps_vision():
    model = ModelMemory(6900 * MIB, 1600 * MIB, 69_632, 262_144)
    assert jetson_plans(8000 * MIB, model)[0] == (8192, "cpu-mmap")
    assert jetson_plans(10000 * MIB, model)[0] == (8192, "gpu")
    assert jetson_plans(8000 * MIB, model, requested=4096) == [(4096, "cpu-mmap")]
    assert jetson_plans(8000 * MIB, model, requested=32_768) == []
    assert jetson_plans(4000 * MIB, model) == []
