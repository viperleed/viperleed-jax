"""Fixtures for the tests of viperleed_jax.plugin."""

__authors__ = ('Michele Riva (@michele-riva)',)
__created__ = '2026-12-08'

import pytest
from viperleed.calc.files import parameters
from viperleed.plugins import api as plugins_api


@pytest.fixture(name='read_parameters')
def fixture_read_parameters(tmp_path, monkeypatch):
    """Return a function that reads and interprets PARAMETERS lines."""
    monkeypatch.chdir(tmp_path)
    plugins_api.clear_cache()

    def _read(*lines, interpret=True):
        file = tmp_path / 'PARAMETERS'
        file.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        rpars = parameters.read(file)
        if interpret:
            parameters.interpret(rpars, slab=None)
        return rpars
    yield _read
    plugins_api.clear_cache()
