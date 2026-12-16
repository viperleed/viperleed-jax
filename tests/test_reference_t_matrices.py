"""Tests for recalculated reference t-matrices (recalc_ref_t_matrices)."""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-16'

import shutil

import numpy as np
import pytest

from tests.fixtures.cu_111_fixed_l_max import _DATA_PATH, _LARGE_DATA_PATH
from viperleed_jax.from_state import calculator_from_paths

MIXED = """= Vibrational Amplitudes
Cu_surf = Cu 0.101, Ni 0.12
Cu_def = Cu 0.085, Ni 0.07

= Occupations
Cu_surf = Cu 0.6, Ni 0.4
Cu_def = Cu 0.8, Ni 0.2

= Search offsets
"""
VACANCIES = """= Vibrational Amplitudes
Cu_surf = 0.101
Cu_def = 0.085

= Occupations
Cu_surf = 0.7

= Search offsets
"""


def _phaseshifts_for_two_elements(text):
    """Double the two blocks (one per site) of a PHASESHIFTS file.

    The order is Cu_surf Cu, Cu_surf Ni, Cu_def Cu, Cu_def Ni. 'Ni'
    gets the phase shifts of Cu at the other site.
    """
    header, *lines = text.splitlines()
    doubled = [header.replace('2', '4', 1)]
    for i in range(0, len(lines) - 4, 5):
        energy, *surf_def = lines[i : i + 5]
        surf, def_ = surf_def[:2], surf_def[2:]
        doubled += [energy, *surf, *def_, *def_, *surf]
    return '\n'.join(doubled) + '\n'


@pytest.mark.parametrize(
    'vibrocc',
    [
        pytest.param(MIXED, id='two elements'),
        pytest.param(VACANCIES, id='one element, vacancies'),
    ],
)
def test_no_delta_without_displacement(tmp_path, vibrocc):
    """Check that the unperturbed structure has zero delta amplitudes.

    This holds for any tensors, so those of pure Cu are fine.
    """
    shutil.copytree(_DATA_PATH, tmp_path, dirs_exist_ok=True)
    (tmp_path / 'VIBROCC').write_text(vibrocc)
    if 'Ni' in vibrocc:
        with (tmp_path / 'PARAMETERS').open('a') as parameters:
            parameters.write('\nELEMENT_MIX Cu = Cu Ni\n')
        phaseshifts = tmp_path / 'PHASESHIFTS'
        phaseshifts.write_text(
            _phaseshifts_for_two_elements(phaseshifts.read_text())
        )
    (tmp_path / 'DISPLACEMENTS').write_text(
        '== SEARCH s\n= GEO_DELTA\nCu_surf z = -0.05 0.05\n'
    )
    calculator, state = calculator_from_paths(
        tmp_path,
        _LARGE_DATA_PATH / 'Tensors' / 'Tensors_001.zip',
        displacements_path=tmp_path / 'DISPLACEMENTS',
        recalculate_ref_t_matrices=True,
    )
    n_atoms = len([atom for atom in state.slab if not atom.is_bulk])
    assert n_atoms > 1
    assert calculator.ref_t_matrices.shape[1] == n_atoms

    unperturbed = calculator.parameter_space.reference_parameters()
    deltas = calculator.delta_amplitude(unperturbed)
    np.testing.assert_allclose(deltas, 0, atol=1e-9)
    # and the t-matrices enter the result at all
    unperturbed[-1] = 1.0
    assert np.abs(calculator.delta_amplitude(unperturbed)).max() > 1e-3
