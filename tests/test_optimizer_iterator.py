"""Tests for the OptimizerIterator of viperleed_jax.optimization."""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-11-26'

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from viperleed_jax.optimization import optimizer as opt
from viperleed_jax.optimization.iterator import OptimizerIterator

_TARGET = np.array([0.3, 0.6])


@pytest.mark.parametrize('grad', (True, False), ids=('grad', 'grad-free'))
def test_bfgs(grad):
    """Check that the BFGS optimizers run, with and without gradients."""
    rpars = SimpleNamespace(
        VLJ_ALGO=['BFGS'],
        VLJ_CONFIG={'precondition': False},
        vlj_algo_settings={'BFGS': {'grad': grad}},
        )
    calculator = MagicMock()          # with a quadratic R
    calculator.n_free_parameters = len(_TARGET)
    calculator.parameter_space.get_parameter_names.return_value = ['a', 'b']
    calculator.R = lambda x: float(np.sum((x - _TARGET)**2))
    calculator.grad_R = lambda x: 2 * (x - _TARGET)
    iterator = OptimizerIterator(rpars, calculator, starting_x=[0.5, 0.5])
    (optimizer, result), = iterator
    expected = opt.BFGSOptimizer if grad else opt.GradFreeBFGSOptimizer
    assert type(optimizer) is expected
    np.testing.assert_allclose(result.best_x, _TARGET, atol=1e-3)


def test_cmaes_returns_best_of_all_generations():
    """An early generation better than the last ones is the result."""
    calls = []

    def fun(x):
        # The very first evaluation is the global best; all others are worse
        calls.append(x)
        return 0.0 if len(calls) == 1 else 1.0 + float(np.sum(x))

    optimizer = opt.CMAESOptimizer(
        fun=fun, n_generations=8, pop_size=4, convergence_gens=2,
        ftol=1e-12,
        )
    result = optimizer(np.array([0.5, 0.5]))
    assert result.best_R == 0.0
    np.testing.assert_array_equal(result.best_x, calls[0])
    assert result.R_history[-2:].min() > 0.0
    assert result.metadata["convergence_generations"] == 2
