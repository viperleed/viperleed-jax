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

from tests.test_use_symmetry import assert_close
from viperleed_jax.atom_basis import AtomBasis
from viperleed_jax.lib.derived_quantities.propagtor import (
    PropagatorContext,
    Propagators,
    _maps_propagator,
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


@pytest.mark.parametrize(
    ('state_name', 'operation_classes'),
    (
        ('state_pt_111_10x10_te', ('rotation', 'mirror', 'projection')),
        ('state_ir_100_2x2_o', ('z-only',)),
    ),
)
def test_symmetry_linked_atoms_match_explicit_propagators(
    state_name, operation_classes, request, tmp_path
):
    """Symmetry-mapped propagators equal explicitly calculated ones.

    All atoms of the slab of the state fixture are freely displaced, and each
    class of operation_classes must link at least one of them.
    """
    disp_file_path = tmp_path / 'DISPLACEMENTS'
    disp_file_path.write_text(
        '== SEARCH all\n = GEO_DELTA\n  * L(1-3) xyz = -0.1 0.1 0.01\n'
    )
    disp_file = DisplacementsFile()
    disp_file.read(disp_file_path)
    state = request.getfixturevalue(state_name)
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
    rng = np.random.default_rng(0)
    geo_params = jnp.asarray(rng.uniform(0.1, 0.9, size=space.n_param_split[1]))
    energy_ids = list(range(_N_ENERGIES))
    # The shape is (energies, atoms, lm, lm)
    with_symmetry = np.asarray(propagators(geo_params, energy_ids))
    propagators.use_symmetry = False
    without_symmetry = np.asarray(propagators(geo_params, energy_ids))

    operations = np.array(propagators.leaf_plane_symmetry_operations)
    det = np.round(np.linalg.det(operations))
    identity = np.isclose(operations, np.eye(2)).all(axis=(1, 2))
    zero = np.isclose(operations, 0).all(axis=(1, 2))
    linked_by = {
        'rotation': (det == 1) & ~identity,
        'mirror': det == -1,
        'projection': (det == 0) & ~zero,
        'z-only': zero,
    }
    for operation_class in operation_classes:
        atoms = np.flatnonzero(linked_by[operation_class])
        assert len(atoms) > 0, f'no atom linked by a {operation_class}'
        assert_close(with_symmetry[:, atoms], without_symmetry[:, atoms])


def test_zero_operation_is_replaced_by_identity():
    """Atoms without in-plane displacement need no in-plane operation."""
    orthogonal = _orthogonal_in_plane_operation(np.zeros((2, 2)))
    np.testing.assert_array_equal(orthogonal, np.eye(2))


def test_singular_non_projection_raises():
    """A singular operation that is not a projection is rejected."""
    with pytest.raises(ValueError, match='projection'):
        _orthogonal_in_plane_operation(np.array([[2.0, 0.0], [0.0, 0.0]]))


@pytest.mark.parametrize(
    'singular_values',
    ((1 + 9e-9, 1 + 9e-9), (1 - 9e-9, 1 - 9e-9), (1 + 9e-9, 9e-9), (9e-9, 0)),
)
def test_mappable_operation_has_tensor(singular_values):
    """Operations at the edge of the tolerance are not rejected later on."""
    in_plane = np.diag(singular_values)
    operation = np.eye(3)
    operation[1:, 1:] = in_plane
    assert _maps_propagator(operation)
    symmetry_operations(_L_MAX, _orthogonal_in_plane_operation(in_plane))
