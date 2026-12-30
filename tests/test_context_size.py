import signal
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest

from scripts.context_size import (
    HOST_MEMORY_RESERVE, MIB, PRESSURE_SAMPLES, ModelMemory, available_host_bytes, compile_jobs,
    context_growth_headroom, desktop_plans, jetson_plans, lower_context_tier, next_context_tier, neural_sleep_seconds, pressure_signature,
    select_orin_context, watch_context_growth, watch_host_memory, read_model_memory, memory_sample,
    check_turn_memory, UNIFIED_MINIMUM, UNIFIED_TURN_RESERVE, MEMORY_UNAVAILABLE, prefer_resident_plan,
)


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


def test_manual_reserve_bounds_placement_turns_and_growth(monkeypatch, tmp_path):
    model = ModelMemory(5000 * MIB, 800 * MIB, 32768, 16_384)
    assert desktop_plans(12_000 * MIB, 8000 * MIB, model)[0] == (16_384, "gpu")
    assert jetson_plans(11_000 * MIB, model)[0] == (16_384, "gpu")
    monkeypatch.setenv("PHOSPHOR_RESERVE_MIB", "5000")
    assert desktop_plans(12_000 * MIB, 8000 * MIB, model)[0] == (16_384, "fit")
    assert jetson_plans(11_000 * MIB, model)[0] == (16_384, "cpu-mmap")
    assert context_growth_headroom(8192, 16384, model, "gpu") == 5000 * MIB + 8192 * model.kv_per_token
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 4194304 kB\n")
    monkeypatch.setattr("scripts.context_size.time.sleep", lambda _: None)
    with unittest.TestCase().assertRaises(SystemExit) as failure:
        check_turn_memory("first_turn", meminfo)
    assert failure.exception.code == MEMORY_UNAVAILABLE


def test_neural_idle_sleep_reserves_a_second_model_only_when_needed():
    model = ModelMemory(6900 * MIB, 1600 * MIB, 69_632, 262_144)
    assert neural_sleep_seconds(16_781 * MIB, model, 65_536, "gpu") == 60
    assert neural_sleep_seconds(32_000 * MIB, model, 65_536, "gpu") == 0


def test_pressure_signature_uses_effective_memory_ceiling_across_service_scopes(tmp_path):
    model, projector, meminfo, membership = [tmp_path / name for name in ("model", "projector", "meminfo", "membership")]
    model.write_text("model fixture")
    projector.write_text("projector fixture")
    meminfo.write_text("MemTotal: 32000000 kB\n")
    cgroups = tmp_path / "groups"
    parent = cgroups / "parent"
    child = parent / "child"
    child.mkdir(parents=True)
    (parent / "memory.max").write_text(str(24_000 * MIB))
    (child / "memory.max").write_text("max")
    membership.write_text("0::/parent\n")
    before = pressure_signature(model,projector,meminfo,membership,cgroups)
    membership.write_text("0::/parent/child\n")
    assert pressure_signature(model,projector,meminfo,membership,cgroups)==before
    (child / "memory.max").write_text(str(16_000 * MIB))
    assert pressure_signature(model,projector,meminfo,membership,cgroups)!=before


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
    assert jetson_plans(10500 * MIB, model)[0] == (8192, "cpu-mmap")
    assert jetson_plans(12800 * MIB, model)[0] == (8192, "gpu")
    assert jetson_plans(10500 * MIB, model, requested=4096) == [(4096, "cpu-mmap")]
    assert jetson_plans(10500 * MIB, model, requested=32_768) == []
    assert jetson_plans(4000 * MIB, model) == []


def test_jetson_uses_bounded_partial_offload_when_full_gpu_misses():
    model = ModelMemory(6932 * MIB, 1564 * MIB, 17408, 262144, 50 * MIB, 32, 138 * MIB)
    plans = jetson_plans(9874 * MIB, model, requested=4096)
    assert plans == [(4096, "hybrid-14"), (4096, "cpu-mmap")]
    assert jetson_plans(13000 * MIB, model, requested=4096)[0] == (4096, "gpu")
    assert not jetson_plans(6000 * MIB, model, requested=4096)


def test_jetson_can_keep_the_output_and_projector_on_gpu_with_mapped_embeddings():
    model = ModelMemory(6934 * MIB, 1565 * MIB, 17408, 262144, 50 * MIB, 32, 138 * MIB, 545 * MIB)
    assert jetson_plans(12800 * MIB, model, 16384, prefer_mapped=True)[0] == (16384, "gpu")
    assert jetson_plans(11400 * MIB, model, 16384, prefer_mapped=True)[0] == (16384, "gpu-mapped")
    assert not any(p == "gpu-mapped" for _, p in jetson_plans(10800 * MIB, model, 16384, prefer_mapped=True))
    assert not any(p == "gpu-mapped" for _, p in jetson_plans(11400 * MIB, model, 16384))


def test_cuda_build_scales_to_current_host_memory():
    assert compile_jobs(4_600 * MIB, 4) == 0
    assert compile_jobs(4_608 * MIB, 4) == 1
    assert compile_jobs(8_000 * MIB, 4) == 2
    assert compile_jobs(30_000 * MIB, 2) == 2


def test_requested_desktop_context_is_still_checked_against_memory():
    model = ModelMemory(6900 * MIB, 1600 * MIB, 69_632, 262_144)
    assert desktop_plans(1300 * MIB, 2000 * MIB, model, requested=8192) == []
    assert all(tokens == 8192 for tokens, _ in desktop_plans(13_400 * MIB, 8400 * MIB, model, requested=8192))


def test_live_memory_guard_notifies_only_its_supervisor_after_headroom_falls():
    with patch("scripts.context_size.os.getppid", return_value=123), \
            patch("scripts.context_size.available_host_bytes", side_effect=[HOST_MEMORY_RESERVE, 500 * MIB]), \
            patch("scripts.context_size.time.sleep") as sleep, \
            patch("scripts.context_size.os.kill") as notify:
        watch_host_memory("/proc/meminfo", 123)
    sleep.assert_called_once_with(0.5)
    notify.assert_called_once_with(123, signal.SIGUSR1)


def test_transient_unified_memory_dip_does_not_reduce_context():
    transient = [1500 * MIB, HOST_MEMORY_RESERVE] + [1490 * MIB] * PRESSURE_SAMPLES
    with patch("scripts.context_size.os.getppid", return_value=123), \
            patch("scripts.context_size.available_host_bytes", side_effect=transient), \
            patch("scripts.context_size.time.sleep") as sleep, \
            patch("scripts.context_size.os.kill") as notify:
        watch_host_memory("/proc/meminfo", 123)
    assert sleep.call_count == len(transient) - 1
    notify.assert_called_once_with(123, signal.SIGUSR1)


def test_growth_requires_additional_kv_and_operating_headroom():
    model = ModelMemory(6932 * MIB, 1600 * MIB, 69_632, 262_144)
    target = next_context_tier(4096, model.training_context)
    assert target == 8192
    assert context_growth_headroom(4096, target, model, "gpu") == UNIFIED_MINIMUM + 272 * MIB
    assert context_growth_headroom(4096, target, model, "cpu-mmap") == UNIFIED_MINIMUM + 544 * MIB
    assert context_growth_headroom(4096, target, model, "gpu", 3 * 1024 * MIB) == HOST_MEMORY_RESERVE + 3344 * MIB
    assert next_context_tier(65536, model.training_context) is None


def test_context_growth_waits_for_sustained_idle_headroom(tmp_path):
    model = ModelMemory(6932 * MIB, 1600 * MIB, 69_632, 262_144)
    growth = tmp_path / "growth"
    (tmp_path / "turn-memory.json").write_text(json.dumps({"peak_draw_bytes": UNIFIED_TURN_RESERVE,
                                                           "status": "turn_complete"}))
    with patch("scripts.context_size.os.getppid", return_value=123), \
            patch("scripts.context_size.available_host_bytes", return_value=4000 * MIB), \
            patch("scripts.context_size.backplane_idle", side_effect=[True, False, True, True]), \
            patch("scripts.context_size.time.monotonic", side_effect=[0, 100, 221]), \
            patch("scripts.context_size.time.sleep") as sleep, \
            patch("scripts.context_size.os.kill") as notify:
        watch_context_growth("/proc/meminfo", 123, tmp_path, growth, 4096, model, "gpu")
    assert growth.read_text().strip() == "8192"
    assert sleep.call_count == 3
    notify.assert_called_once_with(123, signal.SIGUSR2)


def test_memory_recovery_reduces_the_previous_actual_context_by_one_tier():
    assert lower_context_tier(65_536) == 32_768
    assert lower_context_tier(32_768) == 16_384
    assert lower_context_tier(16_384) == 8_192
    assert lower_context_tier(4_096) == 4_096
    model = ModelMemory(6932 * MIB, 1600 * MIB, 69_632, 262_144)
    assert jetson_plans(16_499 * MIB, model)[0][0] > 8_192


def test_qwen_hybrid_matches_the_allocated_kv_and_recurrent_buffers(tmp_path):
    dimensions = {
        "block_count": 32, "context_length": 262144, "embedding_length": 4096,
        "attention.head_count": 16, "attention.head_count_kv": 4,
        "attention.key_length": 256, "attention.value_length": 256,
        "full_attention_interval": 4, "ssm.conv_kernel": 4, "ssm.inner_size": 4096,
        "ssm.group_count": 16, "ssm.state_size": 128,
    }
    fields = {"general.architecture": SimpleNamespace(contents=lambda: "qwen35")}
    for name, value in dimensions.items():
        fields["qwen35." + name] = SimpleNamespace(contents=lambda value=value: value)
    weights, projector = tmp_path / "weights", tmp_path / "projector"
    weights.touch()
    projector.touch()
    with patch.dict(sys.modules, {"gguf": SimpleNamespace(GGUFReader=lambda _: SimpleNamespace(fields=fields))}):
        model = read_model_memory(weights, projector, tmp_path)
    assert model.kv_per_token * 8192 == 136 * MIB
    assert model.kv_per_token * 32768 == 544 * MIB
    assert model.recurrent == 50.25 * MIB


def test_current_cgroup_high_and_dirty_cache_bound_available_memory(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 16000000 kB\nSwapFree: 2000000 kB\n")
    membership = tmp_path / "membership"
    membership.write_text("0::/service\n")
    group = tmp_path / "service"
    group.mkdir()
    (group / "memory.max").write_text(str(8192 * MIB))
    (group / "memory.high").write_text(str(4096 * MIB))
    (group / "memory.current").write_text(str(3100 * MIB))
    (group / "memory.stat").write_text(f"inactive_file {500*MIB}\nfile_dirty {200*MIB}\nfile_writeback {50*MIB}\n")
    sample = memory_sample(meminfo, membership, tmp_path)
    assert sample.available == 1246 * MIB
    assert sample.service_current == 3100 * MIB
    assert sample.limiting_group == str(group)


def test_first_turn_rechecks_headroom_after_other_processes_allocate(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable: {UNIFIED_MINIMUM // 1024} kB\n")
    check_turn_memory("listening", meminfo)
    meminfo.write_text("MemAvailable: 2200000 kB\n")
    with unittest.TestCase().assertRaises(SystemExit) as stopped:
        check_turn_memory("speech_detected", meminfo)
    assert stopped.exception.code == MEMORY_UNAVAILABLE


def test_turn_admission_charges_a_wakeup_only_once(tmp_path):
    from sophon_harness.voice_activity import TurnAdmission

    (tmp_path / "turn-memory.json").write_text(json.dumps({
        "peak_draw_bytes": 2 * 1024 * MIB, "wake_peak_draw_bytes": 8958 * MIB,
    }))
    admission = TurnAdmission(tmp_path)
    cold = memory_sample_from_mib(12000)
    warm = memory_sample_from_mib(6400)
    with patch("scripts.context_size.backplane_sleeping", side_effect=[True, False]), \
            patch("scripts.context_size.memory_sample", side_effect=[cold, warm]) as sample:
        assert admission.check("speech_detected")["sleeping"]
        admission.check("turn_committed")
        assert admission.check("speech_detected") == {}
        admission.check("turn_complete")
        assert not admission.check("speech_detected")["sleeping"]
        assert sample.call_count == 2


def memory_sample_from_mib(mib):
    from scripts.context_size import MemorySample

    return MemorySample(mib * MIB, mib * MIB, None, None, 0)


def test_admission_rechecks_a_transient_memory_dip():
    with patch("scripts.context_size.memory_sample", side_effect=[
            memory_sample_from_mib(3500), memory_sample_from_mib(3700)]), \
            patch("scripts.context_size.time.sleep") as sleep:
        assert check_turn_memory("speech_detected") == 3700 * MIB
    sleep.assert_called_once_with(0.25)


def test_idle_growth_does_not_use_pre_turn_idle_memory(tmp_path):
    model = ModelMemory(6932 * MIB, 1600 * MIB, 17_408, 262_144)
    with patch("scripts.context_size.os.getppid", side_effect=[123, 0]), \
            patch("scripts.context_size.backplane_idle") as idle, \
            patch("scripts.context_size.time.sleep"):
        watch_context_growth("/proc/meminfo", 123, tmp_path, tmp_path / "grow", 8192, model, "gpu")
    idle.assert_not_called()


def test_near_fit_jetson_rechecks_without_relaxing_the_reserve():
    model = ModelMemory(7270884256, 1641775200, 17408, 8192, 52690944, 32, 144622336, 572129280)
    available = 10761 * MIB
    plans = jetson_plans(available, model, prefer_mapped=True)
    assert plans[0] == (8192, "hybrid-23")
    with patch("scripts.context_size.time.sleep"), \
            patch("scripts.context_size.available_host_bytes", side_effect=[11112 * MIB, 11200 * MIB]):
        preferred = prefer_resident_plan("/proc/meminfo", available, model, plans)
    assert preferred[0] == (8192, "gpu-mapped")
    with patch("scripts.context_size.time.sleep"), \
            patch("scripts.context_size.available_host_bytes", return_value=10257 * MIB):
        preferred = prefer_resident_plan("/proc/meminfo", available, model, plans)
    assert preferred == jetson_plans(10257 * MIB, model, prefer_mapped=True)
    assert preferred[0][1].startswith("hybrid-") and preferred[0] != plans[0]


@pytest.mark.parametrize(("placement", "available", "anonymous"), [
    ("hybrid-23", 7000, 4700),
    ("cpu-mmap", 11400, 600),
])
def test_fallback_rechecks_same_window_after_sustained_idle_headroom(tmp_path, placement, available, anonymous):
    model = ModelMemory(7270884256, 1641775200, 17408, 8192, 52690944, 32, 144622336, 572129280)
    request = tmp_path / "recheck"
    with patch("scripts.context_size.os.getppid", return_value=123), \
            patch("scripts.context_size.available_host_bytes", return_value=available * MIB), \
            patch("scripts.context_size.resident_anonymous_bytes", return_value=anonymous * MIB), \
            patch("scripts.context_size.backplane_idle", side_effect=[True, False, True, True]), \
            patch("scripts.context_size.time.monotonic", side_effect=[0, 100, 221]), \
            patch("scripts.context_size.time.sleep"), patch("scripts.context_size.os.kill") as notify:
        watch_context_growth("/proc/meminfo", 123, tmp_path, request, 4096, model, placement,
                             backplane_pid=321, slots=2)
    assert request.read_text().strip() == "8192"
    notify.assert_called_once_with(123, signal.SIGUSR2)
