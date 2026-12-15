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
