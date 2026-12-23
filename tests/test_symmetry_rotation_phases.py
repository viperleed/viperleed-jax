"""Tests for the phase factors of rotations in the propagator symmetry path.

Rotating a displacement about the surface normal by an angle alpha multiplies
each element of its propagator by a phase that depends on m'' = m' - m only.
symmetry_operations must return exactly these phases and
calculate_propagators must apply them, so that the propagator of a
symmetry-equivalent atom follows from that of the inequivalent one. The
reference here is the propagator of the rotated displacement, calculated
directly. A complex conjugate of the phases corresponds to the inverse
rotation and must be detected.

The in-plane operations that PropagatorContext takes from the parameter tree
are checked on a p3m1 slab, whose symmetry-linked atoms are related by
120-degree rotations and mirrors, and on a p4m slab with atoms that are linked
only along z.
"""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-22'

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from viperleed.calc.files.new_displacements.file import DisplacementsFile

from viperleed_jax.atom_basis import AtomBasis
from viperleed_jax.lib.derived_quantities.propagtor import (
    PropagatorContext,
    Propagators,
    _orthogonal_in_plane_operation,
)
from viperleed_jax.lib.math import spherical_harmonics_components
from viperleed_jax.lib.tensor_leed.propagator import (
    calc_propagator,
    calculate_propagators,
    symmetry_operations,
)
from viperleed_jax.parameter_space import ParameterSpace

jax.config.update('jax_enable_x64', True)

_L_MAX = 2
_KAPPA = 1.3  # arbitrary non-zero wave number
# Displacement in LEED coordinates (z, x, y): off the axis, all components
# non-zero, so that the propagator has non-trivial complex elements.
_DISPLACEMENT = np.array([0.5, 0.7, -0.4])
_ATOL = 1e-12


def _propagator(displacement):
    vector = jnp.asarray(displacement, dtype=float)
    components = spherical_harmonics_components(_L_MAX, vector)
    return np.asarray(calc_propagator(_L_MAX, vector, components, _KAPPA))


@pytest.mark.parametrize('angle', (2 * np.pi / 3, np.pi / 2, -np.pi / 3))
def test_rotation_phases_match_direct_propagator(angle):
    """A rotated copy of an atom gets the propagator of the rotated vector."""
    cos, sin = np.cos(angle), np.sin(angle)
    in_plane = np.array([[cos, -sin], [sin, cos]])
    rotated = _DISPLACEMENT.copy()
    rotated[1:] = in_plane @ _DISPLACEMENT[1:]

    # Atom 0 is calculated explicitly, atom 1 is its rotated copy.
    operations = [
        symmetry_operations(_L_MAX, op)[0] for op in (np.eye(2), in_plane)
    ]
    context = PropagatorContext(
        kappa=jnp.array([_KAPPA]),
        static_propagators=jnp.zeros((0,)),
        propagator_transpose_int=jnp.zeros(2, dtype=jnp.int32),
        symmetry_operations=jnp.asarray(np.array(operations)),
        propagator_id=jnp.zeros(2, dtype=jnp.int32),
        is_dynamic_propagator=jnp.ones(2, dtype=bool),
    )
    result = calculate_propagators(
        context,
        jnp.asarray(_DISPLACEMENT)[None, :],
        [0],  # energy index
        1,  # batch_energies
        1,  # batch_atoms
        _L_MAX,
        True,  # use_symmetry
    )
    result = np.asarray(result)[0]  # shape (atoms, lm, lm)

    phases = np.asarray(operations[1])
    assert np.abs(phases - phases.conj()).max() > 0.5  # genuinely complex
    np.testing.assert_allclose(
        result[0], _propagator(_DISPLACEMENT), atol=_ATOL
    )
    np.testing.assert_allclose(result[1], _propagator(rotated), atol=_ATOL)


_N_ENERGIES = 2
_RTOL = 1e-8
_ATOL = 1e-12  # relative to the largest element of the array
_ALL_FREE = '== SEARCH all\n = GEO_DELTA\n  * L(1-3) xyz = -0.1 0.1 0.01\n'


def _operation_class(operation):
    """Return the class of a 2x2 in-plane operation."""
    if np.allclose(operation, 0):
        return 'z-only'
    det = round(np.linalg.det(operation))
    if det == 1:
        return 'identity' if np.allclose(operation, np.eye(2)) else 'rotation'
    return {-1: 'mirror', 0: 'projection'}[det]


@pytest.fixture(name='with_and_without_symmetry')
def fixture_with_and_without_symmetry(request, tmp_path):
    """Return operation classes and propagators with and without symmetry.

    All atoms of the slab of the state fixture request.param are freely
    displaced. The propagators have
    shape (energies, atoms, lm, lm), and atom i has operation classes[i].
    """
    disp_file_path = tmp_path / 'DISPLACEMENTS'
    disp_file_path.write_text(_ALL_FREE)
    disp_file = DisplacementsFile()
    disp_file.read(disp_file_path)
    state = request.getfixturevalue(request.param)
    space = ParameterSpace(AtomBasis(state.slab), state.rpars)
    space.apply_search_segment(disp_file.next(0.9))
    propagators = Propagators(
        space,
        kappa=np.linspace(1.1, 1.3, _N_ENERGIES),
        energies=np.arange(_N_ENERGIES, dtype=float),
        batch_energies=1,
        batch_atoms=1,
        max_l_max=_L_MAX,
        use_symmetry=True,
    )
    classes = np.array(
        [
            _operation_class(op)
            for op in propagators.leaf_plane_symmetry_operations
        ]
    )
    rng = np.random.default_rng(0)
    geo_params = jnp.asarray(
        rng.uniform(0.1, 0.9, size=space.n_param_split[1])
    )
    energy_ids = list(range(_N_ENERGIES))
    with_symmetry = np.asarray(propagators(geo_params, energy_ids))
    propagators.use_symmetry = False
    without_symmetry = np.asarray(propagators(geo_params, energy_ids))
    return classes, with_symmetry, without_symmetry


@pytest.mark.parametrize(
    ('with_and_without_symmetry', 'operation_class'),
    (
        ('state_pt_111_10x10_te', 'rotation'),
        ('state_pt_111_10x10_te', 'mirror'),
        ('state_pt_111_10x10_te', 'projection'),
        ('state_ir_100_2x2_o', 'z-only'),
    ),
    indirect=['with_and_without_symmetry'],
)
def test_symmetry_linked_atoms_match_explicit_propagators(
    with_and_without_symmetry, operation_class
):
    """Symmetry-mapped propagators equal explicitly calculated ones."""
    classes, with_symmetry, without_symmetry = with_and_without_symmetry
    atoms = np.flatnonzero(classes == operation_class)
    assert len(atoms) > 0, f'no atom linked by a {operation_class}'

    scale = np.abs(without_symmetry).max()
    np.testing.assert_allclose(
        with_symmetry[:, atoms],
        without_symmetry[:, atoms],
        rtol=_RTOL,
        atol=_ATOL * scale,
    )


def test_orthogonal_operations_are_unchanged():
    """Rotations and mirrors pass through the polar step."""
    mirror = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert _orthogonal_in_plane_operation(mirror) is mirror


def test_projection_is_replaced_by_polar_factor():
    """A rank-1 projection becomes orthogonal and agrees on its row space."""
    direction = np.array([np.cos(0.3), np.sin(0.3)])
    projection = np.outer(direction, direction)
    orthogonal = _orthogonal_in_plane_operation(projection)
    np.testing.assert_allclose(orthogonal @ orthogonal.T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(
        orthogonal @ direction, projection @ direction, atol=1e-12
    )


def test_zero_operation_is_replaced_by_identity():
    """Atoms without in-plane displacement need no in-plane operation."""
    orthogonal = _orthogonal_in_plane_operation(np.zeros((2, 2)))
    np.testing.assert_array_equal(orthogonal, np.eye(2))


def test_singular_non_projection_raises():
    """A singular operation that is not a projection is rejected."""
    with pytest.raises(ValueError, match='projection'):
        _orthogonal_in_plane_operation(np.array([[2.0, 0.0], [0.0, 0.0]]))
