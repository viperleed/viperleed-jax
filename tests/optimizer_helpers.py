"""Helpers for tests of the OptimizerIterator."""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-22'
__license__ = 'GPLv3+'

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from viperleed_jax.optimization.iterator import OptimizerIterator
from viperleed_jax.plugin.parameters import DEFAULTS, PLUGIN_NAME


def quadratic_iterator(
    algos,
    target,
    settings,
    cmaes_settings=None,
    start=(0.5, 0.5),
    precondition=True,
    preoptimize_v0r=False,
    **kwargs,
):
    """Return an OptimizerIterator for the R factor |x - target|^2.

    Parameters
    ----------
    algos : sequence of str
        The algorithms to run, as in VLJ_ALGO.
    target : numpy.ndarray
        Position of the minimum of R.
    settings : dict
        Settings of the algorithms, as in VLJ_ALGO. Defaults are used
        for those not given.
    cmaes_settings : dict, optional
        Settings for CMA-ES. Default is a short run.
    start : numpy.ndarray, optional
        The reference parameters, i.e., the starting point.
    precondition, preoptimize_v0r : bool, optional
        Values of the corresponding VLJ_CONFIG entries.
    **kwargs
        Passed on to OptimizerIterator.
    """
    start = np.array(start, dtype=float)
    if cmaes_settings is None:
        cmaes_settings = {'max_gens': 10, 'pop': 8, 'ftol': 1e-3,
                          'convergence_gens': 3}
    all_settings = copy.deepcopy(DEFAULTS)
    all_settings['VLJ_ALGO'].update(
        algorithms=list(algos), CMAES=cmaes_settings, **settings
    )
    all_settings['VLJ_CONFIG'].update(
        precondition=precondition, preoptimize_v0r=preoptimize_v0r
    )
    rpars = SimpleNamespace(
        backend_settings={PLUGIN_NAME: all_settings}, LOG_LEVEL=20
    )
    calculator = MagicMock()
    calculator.n_free_parameters = len(target)
    calculator.parameter_space.get_parameter_names.return_value = ['a', 'b']
    calculator.parameter_space.reference_parameters.return_value = start
    calculator.R = lambda x: float(np.sum((x - target)**2))
    calculator.grad_R = lambda x: 2 * (x - target)
    return OptimizerIterator(rpars, calculator, **kwargs)
