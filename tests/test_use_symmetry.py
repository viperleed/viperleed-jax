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

import jax.numpy as jnp
import numpy as np
import pytest

_N_PARAMETER_SETS = 3
_RTOL = 1e-8
_ATOL = 1e-12  # relative to the largest element of each array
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
