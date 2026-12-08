from hashlib import sha256
from types import SimpleNamespace

import huggingface_hub
import pytest

from scripts import fetch_phosphor


def content_hash(value):
    return sha256(value).hexdigest()


@pytest.fixture
def existing_bundle(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    unchanged = weights / "backplane.gguf"
    unchanged.write_bytes(b"qualified backplane")
    voice = weights / "speech/default.safetensors"
    voice.parent.mkdir()
    voice.write_bytes(b"previous conditioning")
    (weights / ".verified").touch()
    expected = {
        "backplane.gguf": content_hash(b"qualified backplane"),
        "speech/default.safetensors": content_hash(b"new conditioning"),
    }
    return weights, voice, unchanged, expected


def mock_download(monkeypatch, content):
    voice_name = "speech/default.safetensors"

    def fetch(*args, local_dir, allow_patterns, **kwargs):
        assert [name for name in allow_patterns if name.endswith((".gguf", ".safetensors"))] == [voice_name]
        target = local_dir / voice_name
        target.parent.mkdir(parents=True)
        target.write_bytes(content)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(
        model_info=lambda *args, **kwargs: SimpleNamespace(
            siblings=[SimpleNamespace(rfilename=voice_name, size=len(content))]
        )
    ))


def test_installed_bundle_reuses_unchanged_weights_and_preserves_previous_voice(existing_bundle, monkeypatch):
    weights, voice, unchanged, expected = existing_bundle
    original_inode = unchanged.stat().st_ino
    mock_download(monkeypatch, b"new conditioning")

    fetch_phosphor.install(weights, expected)

    fetch_phosphor.verify(weights, expected)
    assert unchanged.stat().st_ino == original_inode
    backup = weights / ".previous" / content_hash(b"previous conditioning") / "speech" / voice.name
    assert backup.read_bytes() == b"previous conditioning"
    assert (weights / ".verified").read_text().strip() == fetch_phosphor.REVISION


def test_invalid_update_leaves_installed_voice_available(existing_bundle, monkeypatch):
    weights, voice, _, expected = existing_bundle
    mock_download(monkeypatch, b"incorrect conditioning")

    with pytest.raises(SystemExit, match="checksum mismatch"):
        fetch_phosphor.install(weights, expected)

    assert voice.read_bytes() == b"previous conditioning"
    assert not (weights / ".previous").exists()


def test_legacy_install_downloads_only_the_missing_speech_base(existing_bundle, monkeypatch):
    weights, voice, unchanged, expected = existing_bundle
    expected["speech/default.safetensors"] = content_hash(voice.read_bytes())
    ref = "speech/base/config.json"
    config = b"pinned base config"
    expected[ref] = content_hash(config)
    requested = []

    def info(repo, *, revision, **kwargs):
        assert (repo, revision) == (fetch_phosphor.SPEECH_BASE_REPO, fetch_phosphor.SPEECH_BASE_REVISION)
        return SimpleNamespace(siblings=[SimpleNamespace(rfilename=ref, size=len(config))])

    def download(repo, *, revision, local_dir, allow_patterns, **kwargs):
        requested.append((repo, revision, allow_patterns))
        target = local_dir / ref
        target.parent.mkdir(parents=True)
        target.write_bytes(config)

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=info))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    backplane_inode = unchanged.stat().st_ino
    voice_inode = voice.stat().st_ino

    fetch_phosphor.install(weights, expected)

    assert requested == [(fetch_phosphor.SPEECH_BASE_REPO, fetch_phosphor.SPEECH_BASE_REVISION, [ref])]
    fetch_phosphor.verify(weights, expected)
    assert (unchanged.stat().st_ino, voice.stat().st_ino) == (backplane_inode, voice_inode)
