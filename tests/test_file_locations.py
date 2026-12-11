from pathlib import Path

from sophon_harness.file_locations import file_locations


def test_configured_desktop_and_localized_documents_are_resolved_without_shell(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr("sophon_harness.file_locations.shutil.which", lambda _: None)
    (tmp_path / "user-dirs.dirs").write_text(
        'XDG_DESKTOP_DIR="$HOME/Work Space"\n'
        'XDG_DOCUMENTS_DIR="/tmp/Archivo"\n'
        'XDG_DOWNLOAD_DIR="$(should-not-run)"\n'
    )
    folders = file_locations()["folders"]
    assert folders["desktop"] == str(tmp_path / "Work Space")
    assert folders["documents"] == "/tmp/Archivo"
    assert folders["downloads"] is None
