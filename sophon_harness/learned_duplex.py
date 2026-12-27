"""Activate a qualified, memory-aware duplex turn component from the model bundle."""
from __future__ import annotations

import json
import os
from pathlib import Path


def available_memory_bytes():
    available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    try:
        relative = next(line.split(':', 2)[2].strip() for line in Path('/proc/self/cgroup').read_text().splitlines()
                        if line.startswith('0::'))
        root = Path('/sys/fs/cgroup') / relative.lstrip('/')
        for directory in (root, *root.parents):
            if not directory.is_relative_to('/sys/fs/cgroup'):
                break
            maximum = (directory / 'memory.max').read_text().strip()
            if maximum != 'max':
                remaining = int(maximum) - int((directory / 'memory.current').read_text())
                available = min(available, remaining)
    except (OSError, ValueError, StopIteration):
        pass
    return available


def load_turn_policy(log, *, backplane=None):
    selected = os.environ.get('PHOSPHOR_DUPLEX_COMPONENT')
    upstream = os.environ.get('PHOSPHOR_DUPLEX_UPSTREAM')
    original = os.environ.get("PHOSPHOR_TEST_NATIVE_FLOOR")
    native = os.environ.get("PHOSPHOR_TEST_MODEL_FLOOR")
    if native:
        from training_suite.sophon_model_floor import ModelTurnPolicy, RemoteTurnPolicy

        if original or os.environ.get("PHOSPHOR_NATIVE_DUPLEX_TIMING") != "1":
            raise ValueError("native model floor requires the matching capture clock")
        if native == "phosphor" and backplane is not None:
            policy = ModelTurnPolicy(backplane.native_floor)
            policy.warmup(log)
        elif native == "prism" and backplane is None:
            policy = RemoteTurnPolicy()
        else:
            raise ValueError("native floor must use the active model")
        log(event="duplex_turn_policy_ready", threshold=policy.threshold, decision_model=native)
        return policy
    if original:
        from training_suite.sophon_native_server import configure_scoped_cuda
        from training_suite.sophon_original_turn import NativeTeacherPolicy

        if not upstream or os.environ.get("PHOSPHOR_NATIVE_DUPLEX_TIMING") != "1":
            raise ValueError("Original turn decisions require the scoped native timing replay")
        configure_scoped_cuda(10488)
        policy = NativeTeacherPolicy(Path(original), Path(upstream), threads=4, device="cuda:0")
        policy.warmup(log)
        log(event="duplex_turn_policy_ready", threshold=policy.threshold, device="cuda",
            decision_model="DuplexJev-4B-Para")
        return policy
    if not selected or not upstream:
        return None
    root = Path(selected)
    if not (root / 'readout.json').is_file():
        return None
    try:
        descriptor = json.loads((root / 'readout.json').read_text())
        qualification = json.loads((root / 'qualification.json').read_text())
        if qualification['checkpoint_sha256'] != descriptor['readout_sha256'] or not all(qualification['gates'].get(name) is True for name in ('within_pause_false_release', 'backchannel_false_release', 'handoff_teacher_retention')):
            raise ValueError('learned duplex component has not passed its frozen acoustic gates')
        encoder = json.loads((root / 'encoder.json').read_text())
        if qualification.get('encoder_sha256') != encoder['files']['encoder.safetensors']['sha256']:
            raise ValueError('duplex qualification refers to a different acoustic encoder')
        weights = root / 'encoder.safetensors'
        required = weights.stat().st_size * 3 + 512 * 1024**2
        if available_memory_bytes() < required:
            log(event='duplex_turn_policy_unavailable', reason='insufficient_memory', required_bytes=required)
            return None
        import torch
        from training_suite.sophon_duplex_policy import LearnedDuplexTurnPolicy

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        # Private scoped qualification can compare the exact CUDA acoustic
        # tower with the host implementation under a larger reserved budget.
        device = os.environ.get('PHOSPHOR_DUPLEX_TEST_DEVICE', 'cpu')
        if device not in {'cpu', 'cuda'}:
            raise ValueError('invalid duplex qualification device')
        policy = LearnedDuplexTurnPolicy(root, Path(upstream), device=device)
        log(event='duplex_turn_policy_ready', encoder_bytes=weights.stat().st_size, threshold=policy.threshold, device=device)
        return policy
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        log(event='duplex_turn_policy_unavailable', error_type=type(error).__name__)
        return None


def make_turn_gate(policy, log):
    if policy is None:
        return None
    from training_suite.sophon_duplex_policy import DuplexTurnGate
    if os.environ.get("PHOSPHOR_NATIVE_DUPLEX_TIMING") == "1":
        return DuplexTurnGate(policy, log=log, native_timing=True)
    return DuplexTurnGate(policy, log=log)


def speech_boundaries(policy, log, probabilities, silence, *, start_ms):
    from training_suite.sophon_vad import SophonVoiceBoundaries

    gate = make_turn_gate(policy, log)
    if os.environ.get("PHOSPHOR_NATIVE_DUPLEX_TIMING") == "1":
        return SophonVoiceBoundaries.native_timing(gate)
    return SophonVoiceBoundaries(probabilities, start_ms=start_ms, draft_silence_ms=min(64, silence - 32),
                                 commit_silence_ms=silence, min_draft_speech_ms=320, learned_turn_gate=gate)
