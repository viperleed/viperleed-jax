"""Module displacements/regex."""

__authors__ = ('Alexandra M. Imre (@alexmiame)', 'Paul Haidegger (@PaulHai7)')
__created__ = '2024-02-22'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

from functools import partial

import jax
import jax.numpy as jnp

from viperleed_jax import jax_config  # noqa: F401  # Configure JAX
from viperleed_jax.constants import BOHR


@jax.jit
def sum_intensity(prefactors, reference_amplitudes, delta_amplitudes):
    """Return the beam intensities from reference and delta amplitudes.

    Parameters
    ----------
    prefactors : array, shape (n_energies, n_beams)
        Prefactors from `intensity_prefactors`.
    reference_amplitudes : array, shape (n_energies, n_beams)
        Complex amplitudes from the reference calculation.
    delta_amplitudes : array, shape (n_energies, n_beams)
        Complex amplitude changes due to the perturbation.

    Returns
    -------
    array, shape (n_energies, n_beams)
        The intensities.
    """
    return prefactors * abs(reference_amplitudes + delta_amplitudes) ** 2


def compute_wave_vectors(ref_data, theta, phi, trar, beam_indices):
    """Return incident and outgoing wave vectors in atomic units.

    Parameters
    ----------
    ref_data : RefCalcParams
        Supplies energies, v0r and v0i (Hartree), one value per energy.
    theta, phi : float
        Polar and azimuthal angle of incidence in radians.
    trar : array, shape (2, 2)
        Reciprocal unit cell.
    beam_indices : array, shape (n_beams, 2)
        (h, k) of the beams.

    Returns
    -------
    in_k_vacuum, in_k_perp_vacuum : array, shape (n_energies,)
        Incident wave number and its surface-normal component in vacuum.
    out_k_perp, out_k_perp_vacuum : array, shape (n_energies, n_beams)
        Surface-normal component of the outgoing wave vectors inside the
        crystal and in vacuum.
    """
    e_kin = ref_data.energies
    v_real = ref_data.v0r
    v_imag = ref_data.v0i
    n_energies = e_kin.shape[0]
    n_beams = beam_indices.shape[0]
    # incident wave vector
    in_k_vacuum = jnp.sqrt(jnp.maximum(0, 2 * (e_kin - v_real)))
    in_k_par = in_k_vacuum * jnp.sin(theta)  # parallel component
    in_k_par_2 = in_k_par * jnp.cos(phi)  # shape =( n_energy )
    in_k_par_3 = in_k_par * jnp.sin(phi)  # shape =( n_energy )
    in_k_perp_vacuum = (
        2 * e_kin - in_k_par_2**2 - in_k_par_3**2 - 2 * 1j * v_imag
    )
    in_k_perp_vacuum = jnp.sqrt(in_k_perp_vacuum)

    # outgoing wave vector components
    in_k_par_components = jnp.broadcast_to(
        jnp.stack((in_k_par_2, in_k_par_3), axis=1)[:, :, None],
        (n_energies, 2, n_beams),
    )  # shape =(n_en ,2 ,n_beams)
    out_wave_vec = jnp.dot(beam_indices, trar)  # shape =(n_beams, 2)
    out_wave_vec = jnp.outer(
        jnp.ones_like(e_kin), out_wave_vec.transpose()
    ).reshape((n_energies, 2, n_beams))  # shape =(n_en , n_beams)
    out_k_par_components = in_k_par_components + out_wave_vec

    # out k vector
    out_k_perp_vacuum = (
        2 * jnp.outer(e_kin - v_real, jnp.ones(shape=(n_beams,)))
        - out_k_par_components[:, 0, :] ** 2
        - out_k_par_components[:, 1, :] ** 2
    ).astype(dtype='complex64')
    out_k_perp = jnp.sqrt(
        out_k_perp_vacuum
        + 2 * jnp.outer(v_real - 1j * v_imag, jnp.ones(shape=(n_beams,)))
    )
    out_k_perp_vacuum = jnp.sqrt(out_k_perp_vacuum)

    return in_k_vacuum, in_k_perp_vacuum, out_k_perp, out_k_perp_vacuum


@partial(jax.jit, static_argnames=['n_beams'])
def intensity_prefactors(onset_height_change, n_beams, theta, wave_vectors):
    """Return the factors that convert squared amplitudes to intensities.

    The factors contain two contributions: the ratio of the
    surface-normal wave-vector components of the outgoing and incident
    beams in vacuum, and the change in attenuation of the beams due to a
    shift of the onset height of the inner potential.

    Parameters
    ----------
    onset_height_change : array, shape (1,)
        Change of the onset height of the inner potential in Angstrom,
        with respect to the reference calculation.
    n_beams : int
        Number of beams. Compiled as static argument.
    theta : float
        Polar angle of incidence in radians.
    wave_vectors : tuple of array
        Wave vectors as returned by `compute_wave_vectors`.

    Returns
    -------
    array, shape (n_energies, n_beams)
        The prefactors. Zero for evanescent beams, for which the normal
        component of the wave vector in vacuum is imaginary.
    """
    # from lib_intensity
    (in_k_vacuum, in_k_perp_vacuum, out_k_perp, out_k_perp_vacuum) = (
        wave_vectors
    )

    a = out_k_perp_vacuum
    c = in_k_vacuum * jnp.cos(theta)

    # TODO: re-check if it should be a.real or abs(a)
    return (
        abs(
            jnp.exp(
                -1j
                * onset_height_change
                / BOHR
                * (
                    jnp.outer(in_k_perp_vacuum, jnp.ones(shape=(n_beams,)))
                    + out_k_perp
                )
            )
        )
        ** 2
        * a.real
        / jnp.outer(c, jnp.ones(shape=(n_beams,))).real
    )
