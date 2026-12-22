"""Tests for the phase factors of rotations in the propagator symmetry path.

Rotating a displacement about the surface normal by an angle alpha multiplies
each element of its propagator by a phase that depends on m'' = m' - m only.
symmetry_operations must return exactly these phases and
calculate_propagators must apply them, so that the propagator of a
symmetry-equivalent atom follows from that of the inequivalent one. The
reference here is the propagator of the rotated displacement, calculated
directly. A complex conjugate of the phases corresponds to the inverse
rotation and must be detected.
"""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-22'

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from viperleed_jax.lib.math import spherical_harmonics_components
from viperleed_jax.lib.derived_quantities.propagtor import PropagatorContext
from viperleed_jax.lib.tensor_leed.propagator import (
    calc_propagator,
    calculate_propagators,
    symmetry_operations,
)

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
