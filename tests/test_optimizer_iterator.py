"""Tests for the OptimizerIterator of viperleed_jax.optimization."""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-11-26'

import logging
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


def _quadratic_iterator(algos, target, settings, **kwargs):
    """Return an OptimizerIterator for the R factor |x - target|^2."""
    rpars = SimpleNamespace(
        VLJ_ALGO=list(algos),
        VLJ_CONFIG={'precondition': True, 'preoptimize_v0r': False},
        vlj_algo_settings={
            'CMAES': {'max_gens': 10, 'pop': 8, 'ftol': 1e-3,
                      'convergence_gens': 3},
            **settings,
        },
        LOG_LEVEL=20,
    )
    calculator = MagicMock()
    calculator.n_free_parameters = len(target)
    calculator.parameter_space.get_parameter_names.return_value = ['a', 'b']
    calculator.parameter_space.reference_parameters.return_value = (
        np.array([0.5, 0.5])
    )
    calculator.R = lambda x: float(np.sum((x - target)**2))
    calculator.grad_R = lambda x: 2 * (x - target)
    return OptimizerIterator(rpars, calculator, **kwargs)


@pytest.mark.parametrize('algos', (['LBFGSB'], ['CMAES', 'LBFGSB']),
                         ids='-'.join)
@pytest.mark.parametrize('grad', (True, False), ids=('grad', 'grad-free'))
@pytest.mark.parametrize(
    'target, expected',
    (([0.3, 0.6], [0.3, 0.6]), ([1.4, 0.6], [1.0, 0.6])),
    ids=('inside', 'outside'),
)
def test_lbfgsb(algos, grad, target, expected, caplog):
    """L-BFGS-B finds the minimum, or its projection onto the limits."""
    iterator = _quadratic_iterator(
        algos, np.array(target), {'LBFGSB': {'grad': grad}},
        starting_x=[0.5, 0.5],
    )
    with caplog.at_level(logging.WARNING, logger='viperleed.calc'):
        steps = list(iterator)
    optimizer, result = steps[-1]
    expected_type = opt.LBFGSBOptimizer if grad else opt.GradFreeLBFGSBOptimizer
    assert type(optimizer) is expected_type
    # The limits are respected throughout, not only clipped afterwards
    assert np.all(result.x_history >= 0.0)
    assert np.all(result.x_history <= 1.0)
    assert 'out-of-bounds' not in caplog.text
    assert np.all(result.best_x >= 0.0)
    assert np.all(result.best_x <= 1.0)
    np.testing.assert_allclose(result.best_x, expected, atol=1e-3)


def test_lbfgsb_without_settings_uses_defaults():
    """Without 'LBFGSB' settings, gradients and the default ftol are used."""
    iterator = _quadratic_iterator(
        ['LBFGSB'], np.array([0.3, 0.6]), {}, starting_x=[0.5, 0.5],
    )
    (optimizer, result), = iterator
    assert type(optimizer) is opt.LBFGSBOptimizer
    assert optimizer.options['ftol'] == opt.LBFGSBOptimizer(
        fun=None, grad=lambda x: x
    ).options['ftol']
    np.testing.assert_allclose(result.best_x, [0.3, 0.6], atol=1e-3)
