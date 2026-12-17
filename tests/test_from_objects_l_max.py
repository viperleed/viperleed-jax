"""Tests for the highest l that setup_tl_calculator uses."""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-16'

import copy
from dataclasses import replace

import pytest

from tests.fixtures import cu_111_dynamic_l_max as dynamic
from tests.fixtures import cu_111_fixed_l_max as fixed
from viperleed_jax import from_objects
from viperleed_jax.from_state import run_viperleed_initialization
from viperleed_jax.plugin.parameters import get_settings

_SOURCES = [
    pytest.param(fixed, id='LMAX=10'),
    pytest.param(dynamic, id='LMAX=6-14'),
]


@pytest.fixture(scope='module')
def states():
    """Return the state after initialization for each kind of LMAX."""
    return {
        source: run_viperleed_initialization(source._DATA_PATH)
        for source in (fixed, dynamic)
    }


def _calculator(states, source, **config):
    """Return the calculator that calc/vlj/search.py would use."""
    slab, rpars = copy.deepcopy((states[source].slab, states[source].rpars))
    get_settings(rpars)['VLJ_CONFIG'].update(config)
    return from_objects.setup_tl_calculator(
        slab,
        rpars,
        tensor_path=source._LARGE_DATA_PATH / 'Tensors' / 'Tensors_001.zip',
        phaseshifts_path=source._DATA_PATH / 'PHASESHIFTS',
    )


@pytest.fixture
def one_more_l(monkeypatch):
    """Add one l, with zero amplitudes, to all tensors that are read."""
    read = from_objects.read_tensor_zip

    def _read(*args):
        return {
            name: replace(
                tensor,
                n_phaseshifts_per_energy=tensor.n_phaseshifts_per_energy + 1,
            )
            for name, tensor in read(*args).items()
        }

    monkeypatch.setattr(from_objects, 'read_tensor_zip', _read)


# The stored tensors have up to 10 phase shifts, i.e., l = 0 to 9. They
# come from an older viperleed, which stopped at LMAX - 1.
@pytest.mark.parametrize('source', _SOURCES)
def test_default_without_highest_allowed_l(states, source):
    """Check that no l is added if the tensors stop below LMAX."""
    assert _calculator(states, source).max_l_max == 9


@pytest.mark.usefixtures('one_more_l')
@pytest.mark.parametrize('source', _SOURCES)
def test_default_keeps_highest_l(states, source):
    """Check that no l of the tensors is dropped, also if it is LMAX."""
    assert _calculator(states, source).max_l_max == 10


@pytest.mark.parametrize('source', _SOURCES)
def test_explicit_l_max(states, source):
    """Check that a value in VLJ_CONFIG is used."""
    calculator = _calculator(states, source, **{'t-leed-l_max': 8})
    assert calculator.max_l_max == 8
