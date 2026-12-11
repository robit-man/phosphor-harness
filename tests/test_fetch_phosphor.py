from hashlib import sha1, sha256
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


def test_hub_refresh_downloads_only_changed_components_and_reuses_current_files(existing_bundle, monkeypatch):
    weights, voice, unchanged, expected = existing_bundle
    config = weights / "speech/base/config.json"
    config.parent.mkdir()
    config.write_bytes(b"config")
    expected["speech/base/config.json"] = content_hash(b"config")
    revision = ["a" * 40]
    calls = []

    def info(repo, *, revision: str, **kwargs):
        assert revision == "main"
        assert kwargs["files_metadata"] is True and kwargs["token"] is False
        if repo == fetch_phosphor.SPEECH_BASE_REPO:
            blob = sha1(b"blob 6\0config", usedforsecurity=False).hexdigest()
            siblings = [SimpleNamespace(rfilename="speech/base/config.json", size=6, lfs=None, blob_id=blob)]
        else:
            siblings = [
                SimpleNamespace(rfilename="backplane.gguf", size=unchanged.stat().st_size,
                                lfs=SimpleNamespace(sha256=expected["backplane.gguf"])),
                SimpleNamespace(rfilename="speech/default.safetensors", size=len(b"new conditioning"),
                                lfs=SimpleNamespace(sha256=expected["speech/default.safetensors"])),
            ]
        return SimpleNamespace(sha=current_revision[0], siblings=siblings)

    def download(repo, *, revision, local_dir, allow_patterns, token):
        calls.append((repo, revision, allow_patterns, token))
        downloaded = local_dir / allow_patterns[0]
        downloaded.parent.mkdir(parents=True)
        downloaded.write_bytes(b"new conditioning")

    current_revision = revision
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_kwargs: SimpleNamespace(model_info=info))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    original_inode = unchanged.stat().st_ino

    assert fetch_phosphor.refresh(weights, expected) == ["speech/default.safetensors"]
    assert calls == [(fetch_phosphor.REPO, "a" * 40, ["speech/default.safetensors"], False)]
    assert voice.read_bytes() == b"new conditioning"
    assert unchanged.stat().st_ino == original_inode
    assert (weights / fetch_phosphor.RESTART_PENDING).exists()
    assert fetch_phosphor.read_state(weights)["speech/base/config.json"]["algorithm"] == "git"
    current_revision[0] = "b" * 40
    assert fetch_phosphor.refresh(weights, expected) == []
    fetch_phosphor.ensure(weights, expected)
    assert len(calls) == 1


def test_hub_refresh_rejects_bad_content_before_installing_it(existing_bundle, monkeypatch):
    weights, voice, _, expected = existing_bundle
    published = {name: {"repo": fetch_phosphor.REPO, "revision": "a" * 40,
                        "size": (weights / name).stat().st_size, "algorithm": "sha256", "digest": digest}
                 for name, digest in expected.items()}
    monkeypatch.setattr(fetch_phosphor, "catalog", lambda _: published)

    def download(_repo, *, local_dir, allow_patterns, **kwargs):
        path = local_dir / allow_patterns[0]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x" * voice.stat().st_size)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch_phosphor.refresh(weights, expected)
    assert voice.read_bytes() == b"previous conditioning"
    assert not (weights / fetch_phosphor.RESTART_PENDING).exists()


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
