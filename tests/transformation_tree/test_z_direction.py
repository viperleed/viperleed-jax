"""Tests for the direction of z in DISPLACEMENTS.

Positive z moves atoms away from the bulk. All displacements are compared
with the change of the atom positions that apply_to_slab causes, in
Cartesian POSCAR coordinates.
"""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-16'

import copy

import numpy as np
import pytest
from viperleed.calc.files.new_displacements.file import DisplacementsFile

from viperleed_jax.from_objects import setup_tl_parameter_space
from viperleed_jax.from_state import run_viperleed_initialization
from viperleed_jax.lib.derived_quantities.normalized_occupations import (
    NormalizedOccupations,
)
from viperleed_jax.lib import matrix as matrix_lib
from viperleed_jax.tensor_calculator import TensorLEEDCalculator

from ..viper_init_states import INPUTS_FE2O3_012_CONVERGED

ATOL = 1e-6
S = 0.5**0.5  # component of a normalized [1 1]


# The tests only read the state: apply_to_slab acts on a copy
@pytest.fixture(scope='module')
def state():
    """Return the initialized Fe2O3 slab. All atoms can move freely."""
    return run_viperleed_initialization(INPUTS_FE2O3_012_CONVERGED)


@pytest.fixture
def parameter_space(state, tmp_path):
    """Return a function that makes a ParameterSpace from DISPLACEMENTS."""

    def _make(text):
        path = tmp_path / 'DISPLACEMENTS'
        path.write_text(text)
        disp_file = DisplacementsFile()
        disp_file.read(path)
        space = setup_tl_parameter_space(state.slab, state.rpars)
        if disp_file.offsets is not None:
            space.apply_offsets(disp_file.offsets)
        space.apply_search_segment(disp_file.next(2.0))
        return space

    return _make


def _poscar_displacements(state, space, value):
    """Return {atom number: xyz displacement} for all parameters = value."""
    # Bypass __init__: no tensors are needed to modify a slab
    calculator = TensorLEEDCalculator.__new__(TensorLEEDCalculator)
    calculator._parameter_space = space
    calculator._split_free_params = space.split_free_params()
    calculator.calc_normalized_occupations = NormalizedOccupations(space)
    slab, rpars = copy.deepcopy((state.slab, state.rpars))
    before = {atom.num: atom.pos.copy() for atom in slab}
    calculator.apply_to_slab(slab, rpars, np.full(space.n_free_params, value))
    displacements = {}
    for atom in slab:
        fractional = atom.pos - before[atom.num]
        fractional -= np.round(fractional)
        displacements[atom.num] = slab.ucell @ fractional
    return displacements


def _end_points(state, space, num):
    """Return the two ends of the range of atom num, sorted by z."""
    ends = [_poscar_displacements(state, space, v)[num] for v in (0.0, 1.0)]
    return np.array(sorted(ends, key=lambda xyz: xyz[2]))


@pytest.mark.parametrize(
    'direction, vector',
    [
        pytest.param('z', (0, 0, 1), id='z'),
        pytest.param('xyz[1 0 1]', (S, 0, S), id='xz'),
        pytest.param('xyz[-1 0 1]', (-S, 0, S), id='-xz'),
        pytest.param('xyz[0 1 -1]', (0, S, -S), id='yz down'),
    ],
)
def test_asymmetric_range(state, parameter_space, direction, vector):
    """Check the ends of a range that is not symmetric about zero."""
    space = parameter_space(
        f'== SEARCH s\n= GEO_DELTA\nFe 1 {direction} = -0.05 0.15\n'
    )
    expected = np.outer((-0.05, 0.15), vector)
    expected = expected[np.argsort(expected[:, 2])]
    np.testing.assert_allclose(
        _end_points(state, space, 1), expected, atol=ATOL
    )
    # The symmetry-linked atom has the same z
    np.testing.assert_allclose(
        _end_points(state, space, 2)[:, 2], expected[:, 2], atol=ATOL
    )


@pytest.mark.parametrize(
    'direction, vector',
    [
        pytest.param('z', (0, 0, 1), id='z'),
        pytest.param('xyz[1 0 1]', (S, 0, S), id='xz'),
        pytest.param('y', (0, 1, 0), id='y'),
    ],
)
def test_offset(state, parameter_space, direction, vector):
    """Check the displacement of an atom with an offset and no range."""
    space = parameter_space(
        f'= OFFSETS\ngeo Fe 1 {direction} = 0.1\n'
        '== SEARCH s\n= GEO_DELTA\nFe 5 x = -0.1 0.1\n'
    )
    displacements = _poscar_displacements(state, space, 0.5)
    np.testing.assert_allclose(
        displacements[1], 0.1 * np.array(vector), atol=ATOL
    )
    assert displacements[2][2] == pytest.approx(0.1 * vector[2], abs=ATOL)


@pytest.mark.parametrize('direction', ('x', 'z'))
def test_offset_and_range(state, parameter_space, direction):
    """Check that an offset shifts the center of a range."""
    space = parameter_space(
        f'= OFFSETS\ngeo Fe 1 {direction} = 0.1\n'
        f'== SEARCH s\n= GEO_DELTA\nFe 1 {direction} = -0.05 0.2\n'
    )
    moved = [
        _poscar_displacements(state, space, value)[1]['xyz'.index(direction)]
        for value in (0.0, 1.0)
    ]
    assert sorted(moved) == pytest.approx((0.05, 0.3), abs=ATOL)


@pytest.mark.parametrize(
    'direction, matrix',
    [
        # (x, y, z) of atom 3 = matrix @ (x, y, z) of atom 1
        pytest.param('z', ((1, 0, 0.5), (0, 1, 0), (0, 0, 1)), id='z to x'),
        pytest.param('x', ((1, 0, 0), (0, 1, 0), (0.5, 0, 1)), id='x to z'),
        pytest.param('z', ((1, 0, 0), (0, 1, 0), (0, 0, -1)), id='invert z'),
        pytest.param('y', ((0, 1, 0), (1, 0, 0), (0, 0, 1)), id='in-plane'),
    ],
)
def test_constraint_matrix(state, parameter_space, direction, matrix):
    """Check the displacements of atoms linked by a user-given matrix."""
    matrix_str = ' '.join(f'[{" ".join(map(str, row))}]' for row in matrix)
    space = parameter_space(
        f'== SEARCH s\n= GEO_DELTA\nFe 1 {direction} = -0.05 0.15\n'
        f'= CONSTRAIN\ngeo Fe 3 = [{matrix_str}] Fe 1\n'
    )
    moving = []
    for value in (0.0, 1.0):
        displacements = _poscar_displacements(state, space, value)
        np.testing.assert_allclose(
            displacements[3], np.array(matrix) @ displacements[1], atol=ATOL
        )
        moving.append(displacements[1]['xyz'.index(direction)])
    assert sorted(moving) == pytest.approx((-0.05, 0.15), abs=ATOL)


@pytest.mark.parametrize('direction', ('x', 'y', 'z'))
def test_parameter_name(state, parameter_space, direction):
    """Check that names give the direction of an increasing parameter."""
    space = parameter_space(
        f'== SEARCH s\n= GEO_DELTA\nFe 1 {direction} = -0.1 0.1\n'
    )
    label = space.geo_tree.get_parameter_names()[0].split()[-1]
    moved = _poscar_displacements(state, space, 1.0)[1]
    up = moved['xyz'.index(direction)] > 0
    assert label == (direction if up else f'-{direction}')


def test_matrix_and_vector_conversions_agree():
    """Check that matrices act the same in user and LEED coordinates."""
    rng = np.random.default_rng(1)
    matrix, vectors = rng.random((3, 3)), rng.random((5, 3))
    np.testing.assert_allclose(
        matrix_lib.xyz_vectors_to_zxy(vectors @ matrix.T),
        matrix_lib.xyz_vectors_to_zxy(vectors) @ matrix_lib.xyz_matrix_to_zxy(matrix).T,
    )
    np.testing.assert_array_equal(
        matrix_lib.xyz_vectors_to_zxy([[1, 2, 3]]), [[-3, 1, 2]]
    )
