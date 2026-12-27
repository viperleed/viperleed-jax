"""Module propagators."""

__authors__ = (
    'Alexandra M. Imre (@alexmiame)',
    'Paul Haidegger (@Paulhai7)',
    'Florian Kraushofer (@fkraushofer)',
)
__copyright__ = 'Copyright (c) 2019-2026 ViPErLEED developers'
__created__ = '2024-09-03'
__license__ = 'GPLv3+'

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from viperleed.calc import LOGGER as logger

from viperleed_jax.dense_quantum_numbers import DENSE_QUANTUM_NUMBERS
from viperleed_jax.gaunt_coefficients import CSUM_COEFFS
from viperleed_jax.lib.math import (
    EPS,
    bessel,
    safe_norm,
    spherical_harmonics_components,
)


def calc_propagator(LMAX, c, c_sph_harm_components, kappa):
    """Calculate the propagator for one displacement at one energy.

    Parameters
    ----------
    LMAX : int
        Maximum angular momentum quantum number.
    c : array, shape (3,)
        Displacement (z, x, y) in internal units, see
        `atomic_units.to_internal_displacement_vector`.
    c_sph_harm_components : array
        Spherical harmonics for `c`, as returned by
        `spherical_harmonics_components`. Passed in rather than computed
        here: they do not depend on the energy, so we can compute them
        beforehand and reuse for all energies.
    kappa : complex
        Wave number in atomic units.

    Returns
    -------
    array, shape ((LMAX + 1)**2, (LMAX + 1)**2)
        The propagator. The identity for a vanishing displacement.
    """
    c_norm = safe_norm(c)

    BJ = bessel(kappa * c_norm, 2 * LMAX)
    YLM = c_sph_harm_components

    dense_m_2d = DENSE_QUANTUM_NUMBERS[LMAX][:, :, 2]
    dense_mp_2d = DENSE_QUANTUM_NUMBERS[LMAX][:, :, 3]

    # AI: I don't fully understand this, technically it should be MPP = -M - MP
    dense_mpp = dense_mp_2d - dense_m_2d

    # pre-computed coeffs, capped to LMAX
    capped_coeffs = CSUM_COEFFS[
        : 2 * LMAX + 1, : (LMAX + 1) ** 2, : (LMAX + 1) ** 2
    ]

    idx_lookup = jnp.stack(
        [lpp * lpp + lpp - dense_mpp for lpp in range(2 * LMAX + 1)]
    )  # shape: (2*LMAX+1, n, n)

    # This is the propagator from the origin to C
    propagator = jnp.zeros(
        ((LMAX + 1) ** 2, (LMAX + 1) ** 2), dtype=jnp.complex128
    )

    # we could skip some computations because some elements are guaranteed
    # to give zero contributions, but this would need a way around the
    # non-static array sizes
    for lpp in range(LMAX * 2 + 1):
        bessel_values = BJ[lpp]
        ylm_values = YLM[idx_lookup[lpp]]
        propagator += bessel_values * ylm_values * capped_coeffs[lpp, :, :]

    propagator *= 4 * jnp.pi

    # Using equation (34) from Rous, Pendry 1989 it is easy to show that the
    # propagator for a vanishing displacement is the identity matrix.
    # (The Bessel functions for zero argument are zero for all non-zero orders, thus
    # l''=0 is the only non-zero term in the sum. If l'' is 0, m''=0 and l=l' are
    # necessary conditions.)

    return jnp.where(
        c_norm >= EPS * 100, propagator, jnp.identity((LMAX + 1) ** 2)
    )


# Tolerance for the elements and singular values of symmetry operations
OPERATION_ATOL = 1e-8
# Tolerance for in-plane determinants. As the product of two singular values,
# a determinant can deviate by the sum of their deviations.
DETERMINANT_ATOL = 3 * OPERATION_ATOL


def symmetry_operations(l_max, plane_symmetry_operation):
    """Return the factors that apply an in-plane operation to a propagator.

    Parameters
    ----------
    l_max : int
        Maximum angular momentum quantum number. Compiled as static argument.
    plane_symmetry_operation : 2x2 array
        The in-plane symmetry operation matrix.

    Returns
    -------
    jax.numpy.ndarray, shape=((l_max+1)**2, (l_max+1)**2)
        Tensor that can be applied element-wise to the propagator to apply the
        symmetry operation.
    bool
        Whether the symmetry operation is a mirror operation. If True, the
        propagator should be transposed.
    """
    dense_m_2d = DENSE_QUANTUM_NUMBERS[l_max][:, :, 2]
    dense_mp_2d = DENSE_QUANTUM_NUMBERS[l_max][:, :, 3]
    # AI: I don't fully understand this, technically it should be MPP = -M - MP
    dense_mpp = dense_mp_2d - dense_m_2d

    plane_symmetry_det = np.linalg.det(plane_symmetry_operation)
    if abs(abs(plane_symmetry_det) - 1) > DETERMINANT_ATOL:
        raise ValueError(
            'The determinant of the plane symmetry operation '
            'matrix must be 1 or -1.'
        )
    contains_mirror = plane_symmetry_det < 0
    mirror_x = np.array([[-1.0, 0.0], [0.0, 1.0]])
    if contains_mirror:
        sym_op = plane_symmetry_operation @ mirror_x
    else:
        sym_op = plane_symmetry_operation

    plane_rotation_angle = get_plane_symmetry_operation_rotation_angle(sym_op)
    if np.isnan(plane_rotation_angle):
        # This can sometimes happen for non-geometric linking (?).
        # Would lead to nan-valued R-factors.
        # TODO: catch this in a more robust fashion.
        plane_rotation_angle = 0.
        logger.debug('Plane rotation angle evaluated as nan, replaced by 0.')

    symmetry_tensor = jnp.exp(plane_rotation_angle * 1j * (dense_mpp)).T
    if contains_mirror:
        symmetry_tensor = (-1.0) ** (-dense_mpp) * jnp.exp(
            plane_rotation_angle * 1j * (dense_mpp)
        ).T

    return symmetry_tensor, contains_mirror


def get_plane_symmetry_operation_rotation_angle(plane_symmetry_operation):
    """Return the rotation angle for a plane symmetry operation.

    The rotation angle is calculated for the plane symmetry operation by
    embedding it in 3D space. Note that for non-rotation matrices, a rotation
    will still be calculated, but it will be meaningless.

    Parameters
    ----------
    plane_symmetry_operation : ndarray (2,2)
        In plane symmetry operation matrix.

    Returns
    -------
    float
        Rotation angle in radians.
    """
    return (
        np.log(
            plane_symmetry_operation[0, 0] + 1j * plane_symmetry_operation[1, 0]
        )
        / 1j
    ).real


@partial(jax.checkpoint, static_argnums=(3, 4, 5, 6))
@partial(
    jax.jit,
    static_argnames=['l_max', 'batch_atoms', 'batch_energies', 'use_symmetry'],
)
def calculate_propagators(
    propagtor_context,
    displacements,
    energy_indices,
    batch_energies,
    batch_atoms,
    l_max,
    use_symmetry=True,
):
    """Calculate the propagators of all scatterers.

    Parameters
    ----------
    propagtor_context : PropagatorContext
        Static propagators and the data to map propagators to scatterers.
    displacements : array, shape (n_displacements, 3)
        Displacements (z, x, y) in internal units, see
        `atomic_units.to_internal_displacement_vector`. One per dynamic
        propagator with `use_symmetry`, otherwise one per scatterer.
    energy_indices : array of int
        Indices of the energies for which to calculate propagators.
    batch_energies : int
        Number of energies to process at once. Compiled as static argument.
    batch_atoms : int
        Number of displacements to process at once. Compiled as static
        argument.
    l_max : int
        Maximum angular momentum quantum number. Compiled as static
        argument.
    use_symmetry : bool, optional
        Whether to combine the dynamic propagators with the static ones,
        and to obtain those of linked scatterers by symmetry. If False,
        return the propagators for `displacements` directly. Compiled as
        static argument. By default True.

    Returns
    -------
    array, shape (n_indices, n_scatterers, (l_max + 1)**2, (l_max + 1)**2)
        The propagators.
    """
    # We want the final result indexed as (energies, atom_basis, lm, l'm')
    energy_indices = jnp.array(energy_indices)

    # Precompute the spherical harmonics components for each displacement.
    displacement_components = jax.lax.map(
        lambda disp: spherical_harmonics_components(l_max, disp),
        displacements,
        batch_size=batch_atoms,
    )

    # compute the factors multiplied onto the components
    dense_m_2d = DENSE_QUANTUM_NUMBERS[l_max][:, :, 2]
    dense_mp_2d = DENSE_QUANTUM_NUMBERS[l_max][:, :, 3]

    # AI: I don't fully understand this, technically it should be MPP = -M - MP
    dense_mpp = dense_mp_2d - dense_m_2d

    # pre-computed coeffs, capped to LMAX
    capped_coeffs = CSUM_COEFFS[
        : 2 * l_max + 1, : (l_max + 1) ** 2, : (l_max + 1) ** 2
    ]

    idx_lookup = jnp.stack(
        [lpp * lpp + lpp - dense_mpp for lpp in range(2 * l_max + 1)]
    )  # shape: (2*LMAX+1, n, n)

    @jax.checkpoint
    def apply_prefactors(y_lm):
        def process_lpp(lpp):
            idx = idx_lookup[lpp]  # shape: (lmlm, lmlm)
            coeff = capped_coeffs[lpp]  # shape: (lmlm, lmlm)
            return y_lm[idx] * coeff  # shape: (lmlm, lmlm)

        return jax.lax.map(process_lpp, jnp.arange(2 * l_max + 1))

    components_with_prefactors = jax.lax.map(
        apply_prefactors, displacement_components, batch_size=batch_atoms
    )

    c_norm = jax.vmap(safe_norm)(displacements)
    mapped_bessel_f = jax.vmap(bessel, in_axes=(0, None))

    @jax.checkpoint
    def process_energy(e_idx):
        # --- Dynamic propagators ---
        if len(displacements) > 0:
            # Now call the per-energy dynamic propagator.

            # evaluate bessel functions for all displacements and kappas
            mapped_bessel = mapped_bessel_f(
                c_norm * propagtor_context.kappa[e_idx], 2 * l_max
            )

            dyn = jnp.einsum(
                'ap,aplm->alm',
                mapped_bessel,
                components_with_prefactors,
                optimize='optimal',
            )
            dyn *= 4 * jnp.pi  # pre-factor of 4pi
            dyn = jnp.where(
                c_norm[:, None, None] >= EPS * 100,
                dyn,
                jnp.identity((l_max + 1) ** 2),
            )

        else:
            dyn = jnp.zeros_like(propagtor_context.static_propagators[0])

        if not use_symmetry:
            # If symmetry is not used, return the dynamic propagator directly.
            return dyn

        # --- Static propagators ---
        if len(propagtor_context.static_propagators) == 0:
            stat = jnp.zeros_like(dyn)
        else:
            # Assuming self._static_propagators is indexed as
            # (atom_basis, num_energies, lm, m)
            stat = propagtor_context.static_propagators[:, e_idx, :, :]

        # --- Map to atom basis using propagator_id ---
        mapped_dyn = dyn[propagtor_context.propagator_id]
        mapped_stat = stat[propagtor_context.propagator_id]

        # --- Combine dynamic and static parts ---
        # Condition is broadcast along the last two axes.
        cond = propagtor_context.is_dynamic_propagator[:, None, None]
        combined = jnp.where(cond, mapped_dyn, mapped_stat)
        # combined now has shape (atom_basis, lm, m)

        # --- Apply selective transposition ---
        trans_int = propagtor_context.propagator_transpose_int[:, None, None]
        combined = (1 - trans_int) * combined + trans_int * jnp.transpose(
            combined, (0, 2, 1)
        )
        # --- Apply rotations (symmetry operations) ---
        combined = combined * propagtor_context.symmetry_operations
        return combined

    # Process each energy individually.
    # Each process_energy returns (atom_basis, lm, m); mapping over energies
    # yields shape: (num_energies, atom_basis, lm, m)
    propagators = jax.lax.map(
        process_energy, energy_indices, batch_size=batch_energies
    )

    # Final shape is (energies, atom_basis, lm, m)
    return propagators
