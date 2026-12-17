"""Tests for the onset height of the inner potential."""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-17'

import numpy as np
import pytest
from viperleed.calc.files.new_displacements.file import DisplacementsFile

from tests.viper_init_states import INPUTS_FE2O3_012_CONVERGED
from viperleed_jax.from_objects import setup_tl_parameter_space
from viperleed_jax.from_state import run_viperleed_initialization
from viperleed_jax.lib.derived_quantities.onset_height_change import (
    OnsetHeightChange,
)

# Distance of the outermost atoms (O 17, 18) from the next ones (Fe 1, 2)
GAP = (0.4754733224757676 - 0.4605654983743943) * 29.4583313627999992


@pytest.fixture
def state():
    """Return the initialized Fe2O3 slab."""
    return run_viperleed_initialization(INPUTS_FE2O3_012_CONVERGED)


@pytest.fixture
def height_change(state, tmp_path):
    """Return a function that calculates the change for one z displacement."""

    def _calculate(target, z):
        path = tmp_path / 'DISPLACEMENTS'
        path.write_text(
            f'== SEARCH s\n= GEO_DELTA\n{target} z = {z - 0.1} {z + 0.1}\n'
        )
        displacements = DisplacementsFile()
        displacements.read(path)
        space = setup_tl_parameter_space(state.slab, state.rpars)
        space.apply_search_segment(displacements.next(2.0))
        return OnsetHeightChange(space)(np.array([0.5]))

    return _calculate


# Positive z in DISPLACEMENTS is away from the bulk, a positive change of
# the onset height is into the bulk.
@pytest.mark.parametrize(
    ('target', 'z', 'expected'),
    [
        pytest.param('O 17', 0.2, -0.2, id='top layer outwards'),
        pytest.param('O 17', -0.2, 0.2, id='top layer inwards'),
        pytest.param('O 17', -0.7, GAP, id='second layer is outermost'),
        pytest.param('Fe 1', 0.7, GAP - 0.7, id='second layer moves past'),
        pytest.param('Fe 1', 0.2, 0.0, id='second layer stays below'),
        pytest.param('Fe 11', -0.2, 0.0, id='deepest atoms'),
    ],
)
def test_follows_outermost_atom(height_change, target, z, expected):
    """Check the onset height for displacements along z."""
    assert height_change(target, z) == pytest.approx(expected, abs=1e-6)


def test_unchanged_by_previous_search(state, height_change):
    """Check that the change is relative to the reference calculation."""
    for atom in state.slab:
        atom.storeOriState()
        if atom.num in {17, 18}:
            atom.cartpos[2] += 0.7  # into the bulk, now below Fe 1 and 2
    assert height_change('O 17', 0.2) == pytest.approx(-0.2, abs=1e-6)
