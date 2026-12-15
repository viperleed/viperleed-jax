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
    settings = {
        'VLJ_ALGO': {'algorithms': ['BFGS'], 'BFGS': {'grad': grad}},
        'VLJ_CONFIG': {'precondition': False},
        }
    rpars = SimpleNamespace(backend_settings={'viperleed-jax': settings})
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
