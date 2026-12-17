"""Tests for recalculated reference t-matrices (recalc_ref_t_matrices)."""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-16'

import shutil

import numpy as np
import pytest
from viperleed.calc.files.new_displacements.file import DisplacementsFile

from tests.fixtures.cu_111_fixed_l_max import _DATA_PATH, _LARGE_DATA_PATH
from viperleed_jax.from_objects import (
    setup_tl_calculator,
    setup_tl_parameter_space,
)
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

_TENSORS = _LARGE_DATA_PATH / 'Tensors' / 'Tensors_001.zip'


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


def _prepare_inputs(path, vibrocc, displacements):
    """Write the inputs for Cu(111) with the given VIBROCC to path."""
    shutil.copytree(_DATA_PATH, path, dirs_exist_ok=True)
    (path / 'VIBROCC').write_text(vibrocc)
    (path / 'DISPLACEMENTS').write_text(displacements)
    if 'Ni' in vibrocc:
        with (path / 'PARAMETERS').open('a') as parameters:
            parameters.write('\nELEMENT_MIX Cu = Cu Ni\n')
        phaseshifts = path / 'PHASESHIFTS'
        phaseshifts.write_text(
            _phaseshifts_for_two_elements(phaseshifts.read_text())
        )


def _calculator(path):
    """Return calculator and state for the first block in DISPLACEMENTS."""
    return calculator_from_paths(
        path,
        _TENSORS,
        displacements_path=path / 'DISPLACEMENTS',
        recalculate_ref_t_matrices=True,
    )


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
    _prepare_inputs(
        tmp_path, vibrocc, '== SEARCH s\n= GEO_DELTA\nCu_surf z = -0.05 0.05\n'
    )
    calculator, state = _calculator(tmp_path)
    n_atoms = len([atom for atom in state.slab if not atom.is_bulk])
    assert n_atoms > 1
    assert calculator.ref_t_matrices.shape[1] == n_atoms

    unperturbed = calculator.parameter_space.reference_parameters()
    deltas = calculator.delta_amplitude(unperturbed)
    np.testing.assert_allclose(deltas, 0, atol=1e-9)
    # and the t-matrices enter the result at all
    unperturbed[-1] = 1.0
    assert np.abs(calculator.delta_amplitude(unperturbed)).max() > 1e-3


def test_unchanged_by_previous_search(tmp_path, monkeypatch):
    """Check the second search block without a new reference calculation.

    The first block changes the slab, but the tensors stay the same.
    """
    # The values do not matter here, and the real function is slow
    monkeypatch.setattr(
        'viperleed_jax.tensor_calculator.vib_dependent_tmatrix',
        lambda _, phaseshifts, __, vib_amp: vib_amp * phaseshifts,
    )
    _prepare_inputs(
        tmp_path,
        MIXED,
        '== SEARCH s\n'
        '= VIB_DELTA\nCu_surf = -0.05 0.05\n'
        '= OCC_DELTA\nCu_surf = Cu 0.3 0.7, Ni 0.7 0.3\n',
    )
    calculator, state = _calculator(tmp_path)
    slab, rpars = state.slab, state.rpars
    site = next(site for site in slab.sitelist if site.label == 'Cu_surf')
    calculator.apply_to_slab(
        slab, rpars, np.zeros(calculator.n_free_parameters)
    )
    assert site.vibamp['Cu'] != pytest.approx(0.101, abs=0.01)
    assert site.occ['Cu'] != pytest.approx(0.6, abs=0.01)

    space = setup_tl_parameter_space(slab, rpars)
    displacements = DisplacementsFile()
    displacements.read(tmp_path / 'DISPLACEMENTS')
    space.apply_search_segment(displacements.next(2.0))
    second = setup_tl_calculator(
        slab,
        rpars,
        _TENSORS,
        tmp_path / 'PHASESHIFTS',
        recalculate_ref_t_matrices=True,
    )
    second.set_parameter_space(space)
    np.testing.assert_array_equal(
        second.ref_t_matrices, calculator.ref_t_matrices
    )
