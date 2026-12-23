"""Tests for the use_symmetry setting of the propagator calculation.

With use_symmetry, propagators are calculated only for symmetry-inequivalent
atoms and mapped to the others with a transposition and a phase factor. This
must give the same propagators, and hence delta amplitudes, as calculating
the propagator of every atom explicitly. Propagators depend on geometry only,
so the incidence direction does not enter (Fe2O3 has THETA 0.89, PHI 90).
Observed relative deviations are below 1e-15.
"""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-22'

import shutil

import jax.numpy as jnp
import numpy as np
import pytest

from tests.fixtures.base import LARGE_FILE_PATH
from tests.viper_init_states import INPUTS_FE3O4_111
from viperleed_jax.from_state import calculator_from_paths

_N_PARAMETER_SETS = 3
_RTOL = 1e-8
_ATOL = 1e-12  # relative to the largest element of each array
_FE3O4_TENSORS = LARGE_FILE_PATH / 'Fe3O4_111' / 'Tensors' / 'Tensors_001.zip'
_FE3O4_L_MAX = 4  # enough for the phases of m, and much faster
_CALCULATORS = (
    'cu_111_dynamic_l_max_calculator_with_parameter_space',
    'fe2o3_012_converged_calculator_with_parameter_space_z',
    'fe2o3_012_converged_calculator_with_parameter_space_x',
)


def _with_symmetry(calculator, use_symmetry):
    """Switch the propagator calculation of calculator, return its old state."""
    old = calculator.calc_propagators.use_symmetry
    calculator.calc_propagators.use_symmetry = use_symmetry
    return old


def _propagators(calculator, free_params, use_symmetry):
    _, geo_params, *_ = calculator._split_free_params(jnp.asarray(free_params))
    old = _with_symmetry(calculator, use_symmetry)
    try:
        energy_ids = jnp.arange(0, len(calculator.energies), 7)
        return np.asarray(calculator.calc_propagators(geo_params, energy_ids))
    finally:
        _with_symmetry(calculator, old)


def _delta_amplitudes(calculator, free_params, use_symmetry):
    old = _with_symmetry(calculator, use_symmetry)
    try:
        return np.asarray(calculator.delta_amplitude(free_params))
    finally:
        _with_symmetry(calculator, old)


def _random_parameters(calculator, rng):
    return rng.uniform(
        0.1, 0.9, size=(_N_PARAMETER_SETS, calculator.n_free_parameters)
    )


def _assert_close(actual, expected):
    scale = np.abs(expected).max()
    np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=_ATOL * scale)


@pytest.fixture(name='calculator', params=_CALCULATORS)
def fixture_calculator(request):
    """Return a calculator with a parameter space of symmetry-linked atoms."""
    return request.getfixturevalue(request.param)


class TestUseSymmetry:
    """Compare results with and without the use of symmetry."""

    def test_propagators(self, calculator, rng):
        for params in _random_parameters(calculator, rng):
            _assert_close(
                _propagators(calculator, params, True),
                _propagators(calculator, params, False),
            )

    def test_delta_amplitudes(self, calculator, rng):
        for params in _random_parameters(calculator, rng):
            _assert_close(
                _delta_amplitudes(calculator, params, True),
                _delta_amplitudes(calculator, params, False),
            )

    def test_wrong_symmetry_operation_detected(self, calculator, rng):
        """Corrupting the operation of one atom must make the check fail.

        The transposition flags are not tested the same way: the propagators
        are symmetric matrices, so a wrong flag has no effect.
        """
        context = calculator.calc_propagators.context
        original = jnp.asarray(context.symmetry_operations)
        flat = np.asarray(original).reshape(len(original), -1)
        candidates = np.flatnonzero(~np.isclose(flat, 1).all(axis=1))
        if not len(candidates):
            pytest.skip('All atoms have the trivial symmetry operation')
        params = _random_parameters(calculator, rng)[0]
        reference = _propagators(calculator, params, False)
        context.symmetry_operations = original.at[candidates[:1]].multiply(-1)
        try:
            with pytest.raises(AssertionError):
                _assert_close(_propagators(calculator, params, True), reference)
        finally:
            context.symmetry_operations = original


@pytest.fixture(
    name='fe3o4_calculator',
    scope='module',
    params=('', 'SYMMETRY_FIX = p3\n'),
    ids=('p3m1', 'p3'),
)
def fixture_fe3o4_calculator(request, tmp_path_factory):
    """Return a calculator for Fe3O4(111) with all L1-2 atoms free.

    The slab is p3m1. With its symmetry reduced to p3, atoms are linked by
    120-degree rotations instead of projections.
    """
    path = tmp_path_factory.mktemp('fe3o4_111')
    shutil.copytree(INPUTS_FE3O4_111, path, dirs_exist_ok=True)
    (path / 'DISPLACEMENTS').unlink()
    (path / 'DISPLACEMENTS').write_text(
        '== SEARCH s\n = GEO_DELTA\n  * L(1-2) xyz = -0.05 0.05 0.01\n'
    )
    with (path / 'PARAMETERS').open('a') as parameters:
        parameters.write('\nLMAX = 6 14\n')  # the highest l in the tensors
        parameters.write(request.param)
    calculator, _ = calculator_from_paths(
        path,
        _FE3O4_TENSORS,
        displacements_path=path / 'DISPLACEMENTS',
        t_leed_l_max=_FE3O4_L_MAX,
    )
    return calculator


def test_r_factor_and_gradient(fe3o4_calculator):
    """R and its gradient do not depend on use_symmetry.

    The free parameters of the parameter tree preserve the symmetry of the
    slab, so the random (seeded) point used here is a displacement that
    keeps it. The tolerance is that of the other tests of this module:
    rtol 1e-8, atol 1e-12 times the largest element, for the gradient.
    """
    params = np.random.default_rng(0).uniform(
        0.1, 0.9, fe3o4_calculator.n_free_parameters
    )
    results = []
    for use_symmetry in (True, False):
        old = _with_symmetry(fe3o4_calculator, use_symmetry)
        try:
            results.append(fe3o4_calculator.R_val_and_grad(params))
        finally:
            _with_symmetry(fe3o4_calculator, old)
    (r_with, grad_with), (r_without, grad_without) = results
    np.testing.assert_allclose(r_with, r_without, rtol=_RTOL)
    _assert_close(np.asarray(grad_with), np.asarray(grad_without))
