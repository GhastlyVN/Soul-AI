import subprocess

import pytest

from scripts import alpha_sanity


def test_execution_paths_use_explicit_longer_timeout(monkeypatch):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(kwargs['timeout'])
        return subprocess.CompletedProcess(args[0], 0, '', '')

    monkeypatch.setattr(alpha_sanity.subprocess, 'run', fake_run)

    alpha_sanity.check_cli('scripts.phase0_alpha_run')
    alpha_sanity.check_cli('scripts.phase1_distill_skill')

    assert calls == [alpha_sanity.RUN_TIMEOUT_SECONDS] * 2


def test_cli_checks_keep_short_timeout(monkeypatch):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(kwargs['timeout'])
        return subprocess.CompletedProcess(args[0], 0, '', '')

    monkeypatch.setattr(alpha_sanity.subprocess, 'run', fake_run)

    alpha_sanity.check_cli('scripts.phase1_compressed_skill', '--help')

    assert calls == [alpha_sanity.CLI_TIMEOUT_SECONDS]


def test_cli_failure_remains_explicit(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 2, 'stdout', 'stderr')

    monkeypatch.setattr(alpha_sanity.subprocess, 'run', fake_run)

    with pytest.raises(RuntimeError, match='scripts.phase1_compressed_skill help check'):
        alpha_sanity.check_cli('scripts.phase1_compressed_skill', '--help')


def test_cli_timeout_remains_explicit(monkeypatch):
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs['timeout'])

    monkeypatch.setattr(alpha_sanity.subprocess, 'run', fake_run)

    with pytest.raises(RuntimeError, match='execution timed out after 180 seconds'):
        alpha_sanity.check_cli('scripts.phase0_alpha_run')


def test_read_json_rejects_invalid_and_non_object(tmp_path):
    path = tmp_path / 'meta.json'
    path.write_bytes(b'\xff\n')
    with pytest.raises(ValueError, match='invalid JSON'):
        alpha_sanity._read_json(path)
    path.write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='JSON root must be an object'):
        alpha_sanity._read_json(path)
    path.write_text('[' * 2000, encoding='utf-8')
    with pytest.raises(ValueError, match='invalid JSON'):
        alpha_sanity._read_json(path)


def test_artifact_paths_reject_escape_and_absolute(tmp_path, monkeypatch):
    outside_name = f'{tmp_path.name}-outside.json'
    outside = tmp_path.parent / outside_name
    outside.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(alpha_sanity, 'ROOT', tmp_path)

    with pytest.raises(ValueError, match='must be relative'):
        alpha_sanity._artifact_path(str(outside))
    with pytest.raises(ValueError, match='escapes archive root'):
        alpha_sanity._artifact_path(f'../{outside_name}')

def test_artifact_paths_reject_escape_and_absolute(tmp_path, monkeypatch):
    outside_name = f'{tmp_path.name}-outside.json'
    outside = tmp_path.parent / outside_name
    outside.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(alpha_sanity, 'ROOT', tmp_path)

    with pytest.raises(ValueError, match='must be relative'):
        alpha_sanity._artifact_path(str(outside))
    with pytest.raises(ValueError, match='escapes archive root'):
        alpha_sanity._artifact_path(f'../{outside_name}')

