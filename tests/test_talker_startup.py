from pathlib import Path
import sys

import pytest

from sophon_harness.talker import main


@pytest.mark.parametrize(
    ("base_config_present", "missing_relative_path", "repair_hint"),
    [
        (False, "weights/speech/base/config.json", "Prepare the full Phosphor weights bundle"),
        (True, "source/sophon_expressive/talker220_server.py", "Prepare the pinned Sophon source checkout"),
    ],
)
def test_talker_preflight_reports_missing_file_before_cuda(
    tmp_path: Path, monkeypatch, capsys, base_config_present, missing_relative_path, repair_hint
):
    weights = tmp_path / "weights/speech"
    if base_config_present:
        config = weights / "base/config.json"
        config.parent.mkdir(parents=True)
        config.write_text("{}")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(sys, "argv", [
        "talker", "--source", str(tmp_path / "source"), "--speech-weights", str(weights), "--orin"
    ])

    with pytest.raises(SystemExit) as failure:
        main()

    assert failure.value.code == 2
    error = capsys.readouterr().err
    assert str(tmp_path / missing_relative_path) in error
    assert repair_hint in error


def test_idle_cuda_cache_release_waits_for_all_synthesis_sessions():
    import asyncio
    from types import SimpleNamespace
    from sophon_harness.talker import release_idle_cuda_cache

    async def exercise():
        releases = []
        ready = asyncio.Event()
        complete = asyncio.Event()
        middleware = release_idle_cuda_cache(lambda: releases.append("released"))

        async def first(_request):
            ready.set()
            await complete.wait()
            return "first"

        async def second(_request):
            return "second"

        task = asyncio.create_task(middleware(SimpleNamespace(path="/tts"), first))
        await ready.wait()
        assert await middleware(SimpleNamespace(path="/tts"), second) == "second"
        assert await middleware(SimpleNamespace(path="/health"), second) == "second"
        assert releases == []
        complete.set()
        assert await task == "first"
        assert releases == ["released"]

    asyncio.run(exercise())
