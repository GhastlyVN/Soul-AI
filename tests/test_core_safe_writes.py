"""Core config and memory saves refuse linked or swapped output paths."""

import pytest

from soul.config import Config
from soul.memory import ArchiveMemory


def test_config_save_refuses_symlink(tmp_path):
    victim = tmp_path / 'victim.json'
    victim.write_text('keep\n', encoding='utf-8')
    alias = tmp_path / 'config.json'
    try:
        alias.symlink_to(victim)
    except OSError as error:
        pytest.skip(f'symlink creation is unavailable: {error}')
    with pytest.raises(ValueError):
        Config().save(str(alias))
    assert victim.read_text(encoding='utf-8') == 'keep\n'


def test_archive_memory_save_refuses_symlink(tmp_path):
    victim = tmp_path / 'victim.json'
    victim.write_text('keep\n', encoding='utf-8')
    alias = tmp_path / 'memory.json'
    try:
        alias.symlink_to(victim)
    except OSError as error:
        pytest.skip(f'symlink creation is unavailable: {error}')
    with pytest.raises(ValueError):
        ArchiveMemory().save(str(alias))
    assert victim.read_text(encoding='utf-8') == 'keep\n'

def test_config_load_rejects_non_object_root_and_sections(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='config root must be an object'):
        Config.load(str(path))

    path.write_text('{"model": []}', encoding='utf-8')
    with pytest.raises(ValueError, match='config.model must be an object'):
        Config.load(str(path))


def test_config_load_rejects_invalid_device(tmp_path):
    path = tmp_path / 'config.json'
    for value in ('123', '""'):
        path.write_text('{"device": ' + value + '}', encoding='utf-8')
        with pytest.raises(ValueError, match='config.device must be a non-empty string'):
            Config.load(str(path))


def test_config_load_rejects_invalid_observation_scales(tmp_path):
    path = tmp_path / 'config.json'
    for key, value in (('clip', '0'), ('clip', '-1'), ('clip', 'NaN'),
                       ('clip', 'Infinity'), ('time_scale', '0'),
                       ('time_scale', '"fast"')):
        path.write_text('{"obs": {"' + key + '": ' + value + '}}',
                        encoding='utf-8')
        with pytest.raises(
                ValueError, match=f'{key} must be a finite positive number'):
            Config.load(str(path))


def test_memory_archive_load_rejects_invalid_rows(tmp_path):
    path = tmp_path / 'memory.json'
    path.write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='archive JSON root must be an object'):
        ArchiveMemory().load(str(path))

    path.write_text('{"events": [[]], "skills": []}', encoding='utf-8')
    with pytest.raises(ValueError, match='archive events must be a list of objects'):
        ArchiveMemory().load(str(path))


def test_memory_manager_load_rejects_non_object_root(tmp_path):
    from soul.memory import MemoryManager

    path = tmp_path / 'manager.json'
    path.write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='archive JSON root must be an object'):
        MemoryManager().load(str(path))


def test_config_load_caps_the_json_file(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text('{"padding": "' + 'x' * (1024 * 1024 + 1) + '"}', encoding='utf-8')
    with pytest.raises(ValueError, match='exceeds'):
        Config.load(str(path))
