"""Tests for intensities at oblique incidence.

The data in test_data/Ag_100_oblique stem from a TensErLEED reference
calculation (viperleed calc, tensors kept) for Ag(100) at THETA 12, PHI 30.
Its Tensors_001.zip was read with setup_tl_calculator; the calculator's
reference amplitudes, energies, inner potentials, beams and reciprocal unit
cell were stored in the npz together with OUT/THEOBEAMS.csv (see the README
there).
"""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-11'

import copy
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from viperleed_jax.constants import HARTREE
from viperleed_jax.ref_calc_data import RefCalcOutput, RefCalcParams
from viperleed_jax.tensor_calculator import TensorLEEDCalculator

_DATA_FILE = (
    Path(__file__).parent
    / 'test_data'
    / 'Ag_100_oblique'
    / 'ag100_theta12_phi30.npz'
)
_MAX_REL_DEVIATION = 2e-3  # 2e-4 observed
_BEAMS_AND_EMERGENCE_ENERGY = (
    ((2, 2), 228),
    ((3, 0), 246),
    ((3, 1), 288),
)
_H2_2M = 3.80998212  # hbar^2 / (2 m_e) in eV Angstrom^2
_BOHR = 0.529177211  # Angstrom


@pytest.fixture(name='data', scope='module')
def fixture_data():
    """Return the stored reference-calculation data."""
    with np.load(_DATA_FILE) as npz:
        return {key: npz[key] for key in npz.files}


@pytest.fixture(name='calculator', scope='module')
def fixture_calculator(data):
    """Return a calculator that has only the data for reference intensities."""
    _, n_beams = data['ref_amps'].shape
    # Bypass __init__: it needs a tensor file, which is too large to commit
    calc = TensorLEEDCalculator.__new__(TensorLEEDCalculator)
    calc.ref_calc_params = RefCalcParams(
        energies=data['energies'],
        v0i=data['v0i'],
        v0r=data['v0r'],
        kx_in=None,
        ky_in=None,
        lmax=None,
        n_tensors=0,
        n_beams=n_beams,
    )
    calc.ref_calc_result = RefCalcOutput.__new__(RefCalcOutput)
    calc.ref_calc_result.ref_amps = jnp.asarray(data['ref_amps'])
    calc.energies = jnp.asarray(data['energies'])
    calc.beam_indices = jnp.asarray(data['beam_indices'])
    calc.n_beams = n_beams
    # reciprocal_unit_cell is 2 pi inv(unit_cell), an involution
    calc.unit_cell = 2 * jnp.pi * jnp.linalg.inv(
        jnp.asarray(data['reciprocal_unit_cell'])
    )
    calc.theta = jnp.deg2rad(data['theta_deg'])
    calc.phi = jnp.deg2rad(data['phi_deg'])
    calc.wave_vectors = calc._eval_wave_vectors()
    return calc


@pytest.fixture(name='intensity', scope='module')
def fixture_intensity(calculator):
    """Return the reference intensities, shape (n_energies, n_beams)."""
    return np.asarray(calculator.reference_intensity)


@pytest.fixture(name='intensity_for_onset')
def fixture_intensity_for_onset(calculator):
    """Return a function that gives the intensities for an onset height.

    The onset height is the only free parameter. The scattered amplitudes
    are those of the reference calculation.
    """
    calc = copy.copy(calculator)
    calc._split_free_params = lambda params: (None, params, None, None)
    calc.calc_onset_height_change = lambda geo_params: geo_params[0]
    calc.delta_amplitude = lambda _: jnp.zeros_like(
        calc.ref_calc_result.ref_amps
    )
    return lambda onset: np.asarray(calc.intensity([onset]))


def test_intensity_matches_theobeams(data, intensity):
    """Check I(E) per beam against the TensErLEED reference calculation."""
    theo = data['theo_intensities']
    assert intensity.shape == theo.shape
    emerged = theo > 0
    for i_beam, (hk, theo_beam) in enumerate(
        zip(data['beam_indices'], theo.T)
    ):
        mask = emerged[:, i_beam]
        if not mask.any():  # never emerges in the energy range
            assert not intensity[:, i_beam].any(), hk
            continue
        deviation = np.abs(intensity[mask, i_beam] - theo_beam[mask])
        relative = deviation.max() / theo_beam.max()
        assert relative <= _MAX_REL_DEVIATION, f'beam {hk}: {relative:.4f}'


@pytest.mark.parametrize(('beam', 'energy'), _BEAMS_AND_EMERGENCE_ENERGY)
def test_beam_emergence_energy(data, intensity, beam, energy):
    """Check the energy at which a beam first emerges from the surface."""
    i_beam = [tuple(hk) for hk in data['beam_indices']].index(beam)
    incident_ev = (data['energies'] - data['v0r']) * HARTREE
    first_theo = data['theo_energies'][data['theo_intensities'][:, i_beam] > 0]
    first_plugin = incident_ev[intensity[:, i_beam] > 0]
    assert first_theo[0] == pytest.approx(energy)
    assert first_plugin[0] == pytest.approx(energy, abs=0.5)


def _damping(data):
    """Return the damping of incident plus outgoing wave (1/Angstrom).

    This is the imaginary part of the surface-normal wave vectors inside
    the crystal. The parallel components are the same as in vacuum.
    """
    e_vacuum = data['theo_energies']
    inner_potential = (data['v0r'] + 1j * abs(data['v0i'])) * HARTREE
    e_inside = e_vacuum + inner_potential
    theta, phi = np.deg2rad(data['theta_deg']), np.deg2rad(data['phi_deg'])
    k_par_in = np.outer(
        np.sqrt(e_vacuum / _H2_2M) * np.sin(theta), (np.cos(phi), np.sin(phi))
    )
    g = data['beam_indices'] @ data['reciprocal_unit_cell'] / _BOHR
    k_par_out = k_par_in[:, None, :] + g
    k_in = np.sqrt(e_inside / _H2_2M - (k_par_in**2).sum(axis=-1))
    k_out = np.sqrt(e_inside[:, None] / _H2_2M - (k_par_out**2).sum(axis=-1))
    return k_in.imag[:, None] + k_out.imag


@pytest.mark.parametrize('onset', [0.1, -0.1])
def test_onset_height_changes_intensity(data, intensity_for_onset, onset):
    """Check the effect of the onset height (Angstrom) on the intensities.

    If the onset moves into the bulk (positive), the path in the damping
    crystal is shorter, for the incident and for the outgoing wave, and
    the intensities increase.
    """
    reference = intensity_for_onset(0.0)
    emerged = reference > 0
    assert emerged.any(axis=0).sum() > 1
    ratio = intensity_for_onset(onset)[emerged] / reference[emerged]
    assert (ratio > 1).all() if onset > 0 else (ratio < 1).all()
    expected = np.exp(2 * onset * _damping(data))[emerged]
    assert ratio == pytest.approx(expected, rel=1e-5)
