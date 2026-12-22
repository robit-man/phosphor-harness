import subprocess

import pytest

from scripts.fetch_sources import fetch, runtime_root


def test_unreachable_optional_source_does_not_block_required_sources(tmp_path):
    origin = tmp_path / 'origin'
    origin.mkdir()
    subprocess.run(['git', 'init', '--quiet', str(origin)], check=True)
    subprocess.run(['git', '-C', str(origin), '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                    'commit', '--quiet', '--allow-empty', '-m', 'Fixture'], check=True)
    commit = subprocess.check_output(['git', '-C', str(origin), 'rev-parse', 'HEAD'], text=True).strip()
    optional = {'repository': str(tmp_path / 'unavailable'), 'commit': commit, 'optional': True}
    required = {'repository': str(origin), 'commit': commit}
    destination = tmp_path / 'sources'
    fetch(destination, {'optional': optional, 'required': required})
    assert subprocess.check_output(['git', '-C', str(destination / 'required'), 'rev-parse', 'HEAD'], text=True).strip() == commit
    with pytest.raises(subprocess.CalledProcessError):
        fetch(destination, {'optional': {**optional, 'optional': False}})
    assert runtime_root(destination, {'required': required}) == destination


def test_runtime_update_reuses_exact_previously_authorized_source_revision(tmp_path):
    origin = tmp_path / 'origin'
    origin.mkdir()
    subprocess.run(['git', 'init', '--quiet', str(origin)], check=True)
    (origin / 'source.txt').write_text('committed source')
    subprocess.run(['git', '-C', str(origin), 'add', 'source.txt'], check=True)
    subprocess.run(['git', '-C', str(origin), '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                    'commit', '--quiet', '-m', 'Fixture'], check=True)
    commit = subprocess.check_output(['git', '-C', str(origin), 'rev-parse', 'HEAD'], text=True).strip()
    pins = {'optional': {'repository': str(origin), 'commit': commit, 'optional': True}}
    previous = tmp_path / 'sources-old'
    fetch(previous, pins)
    (previous / 'optional' / 'source.txt').write_text('local working tree edit')
    origin.rename(tmp_path / 'unreachable')
    destination = tmp_path / 'sources-new'
    fetch(destination, pins, [previous])
    assert (destination / 'optional' / 'source.txt').read_text() == 'committed source'
    assert (previous / 'optional' / 'source.txt').read_text() == 'local working tree edit'
    assert subprocess.check_output(['git', '-C', str(destination / 'optional'), 'remote', 'get-url', 'origin'], text=True).strip() == str(origin)
