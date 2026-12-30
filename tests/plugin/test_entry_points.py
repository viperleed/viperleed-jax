"""Tests for the registration of viperleed_jax as a viperleed plugin."""

__authors__ = ('Michele Riva (@michele-riva)',)
__created__ = '2026-12-08'

import subprocess
import sys

import pytest
from viperleed.calc.backends import registry
from viperleed.calc.files.parameters.plugin_parameters import (
    get_declared_parameters,
)
from viperleed.plugins import api as plugins_api

from viperleed_jax.plugin.backend import JaxSearch
from viperleed_jax.plugin.parameters import JaxParameters


@pytest.fixture(autouse=True)
def fixture_fresh_discovery():
    """Discover the plugins anew for each test."""
    plugins_api.clear_cache()
    yield
    plugins_api.clear_cache()


class TestDiscovery:
    """Tests for the discovery of the entry points by viperleed."""

    _keys = {
        'calc.backend.search.viperleed-jax': JaxSearch,
        'calc.parameters.viperleed-jax': JaxParameters,
    }

    @pytest.mark.parametrize('key,cls', _keys.items(), ids=_keys)
    def test_entry_point(self, key, cls):
        """Check that viperleed finds and loads an entry point."""
        extension = plugins_api.get_extension(key)
        assert extension.distribution.name == 'viperleed-jax'
        assert extension.load() is cls

    @pytest.mark.parametrize('alias', ('jax', 'JAX', 'vlj', 'viperleed-jax',
                                       'viperleed_jax'))
    def test_backend_alias(self, alias):
        """Check that the search backend is found by name or alias."""
        name = registry.resolve_backend_name('search', alias)
        assert name == 'viperleed-jax'
        assert registry.get_backend_class('search', name) is JaxSearch

    def test_parameters_declared(self):
        """Check that viperleed knows the parameters of the plugin."""
        declared = get_declared_parameters()
        for param in JaxParameters.parameters:
            assert declared[param] == 'viperleed-jax'

    def test_no_external_plugins(self):
        """Check that the plugin is not found with --no-plugins."""
        plugins_api.set_external_plugins_enabled(False)
        try:
            assert 'viperleed-jax' not in registry.available_backends('search')
        finally:
            plugins_api.set_external_plugins_enabled(True)


_CHECK_NO_JAX = """\
import sys
from viperleed.plugins import api as plugins_api
for extension in plugins_api.iter_extensions('calc'):
    if extension.distribution.name == 'viperleed-jax':
        extension.load()
heavy = sorted(m for m in ('jax', 'jaxlib', 'interpax', 'equinox')
               if m in sys.modules)
print(','.join(heavy))
"""


def test_loading_entry_points_does_not_import_jax():
    """Check that importing the registered modules is cheap."""
    result = subprocess.run(
        [sys.executable, '-c', _CHECK_NO_JAX],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    assert result.stdout.strip() == ''
