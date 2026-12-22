"""Tests for keeping the start and the limits in OptimizerIterator."""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-22'

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from viperleed_jax.analysis.optimization_history import OptimizationHistory
from viperleed_jax.optimization.iterator import OptimizerIterator

_START = np.array([0.4, 0.7])
_LOGGER = 'viperleed.calc'


def _make_iterator(algos, target=_START, grad=True, start=_START,
                   preoptimize_v0r=False):
    """Return an iterator for the R factor |x - target|^2."""
    rpars = SimpleNamespace(
        VLJ_ALGO=list(algos),
        VLJ_CONFIG={'precondition': False, 'preoptimize_v0r': preoptimize_v0r},
        vlj_algo_settings={
            'CMAES': {'max_gens': 6, 'pop': 6, 'ftol': 1e-3,
                      'convergence_gens': 2},
            'SLSQP': {'grad': grad},
            'BFGS': {'grad': grad},
        },
        LOG_LEVEL=20,
    )
    calculator = MagicMock()
    calculator.n_free_parameters = len(target)
    calculator.parameter_space.get_parameter_names.return_value = ['a', 'b']
    calculator.parameter_space.reference_parameters.return_value = start.copy()
    calculator.R = lambda x: float(np.sum((x - target)**2))
    calculator.grad_R = lambda x: 2 * (x - target)
    return OptimizerIterator(rpars, calculator)


def _hook_choice(steps):
    """Return the (optimizer, result) that the caller picks: lowest R."""
    chosen, chosen_R = None, np.inf
    for optimizer, result in steps:
        R = np.nan_to_num(result.best_R, nan=np.inf)
        if chosen is None or R < chosen_R:
            chosen, chosen_R = (optimizer, result), R
    return chosen


@pytest.mark.parametrize(
    'algos',
    (['CMAES'], ['SLSQP'], ['BFGS'], ['CMAES', 'SLSQP']),
    ids='-'.join,
)
@pytest.mark.parametrize('grad', (True, False), ids=('grad', 'grad-free'))
def test_start_kept(algos, grad, caplog):
    """If the minimum is the start, the start is the result."""
    iterator = _make_iterator(algos, grad=grad)
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        steps = list(iterator)
    assert len(steps) == len(algos) + 1
    optimizer, result = _hook_choice(steps)
    np.testing.assert_array_equal(result.best_x, _START)
    assert result.best_R == 0.0
    warnings = [r.getMessage() for r in caplog.records
                if 'starting point is kept' in r.getMessage()]
    assert len(warnings) == 1
    # The warning names the files of the best step that was not applied
    assert 'POSCAR_TLOpt_' in warnings[0]
    assert 'VIBROCC_TLOpt_' in warnings[0]
    # The steps keep the best of their own optimizers
    for _, res in steps[:-1]:
        assert res.best_R == np.nanmin(res.R_history)
    assert steps[-1][0].name == 'start'


@pytest.mark.parametrize(
    'algos', (['CMAES'], ['SLSQP'], ['CMAES', 'SLSQP']), ids='-'.join
)
def test_tie_with_start_applies_start(algos, caplog):
    """A step whose best R equals the one of the start does not win."""
    iterator = _make_iterator(algos)
    iterator.calculator.R = lambda x: 1.0     # flat: every point ties
    iterator.calculator.grad_R = lambda x: np.zeros_like(x)
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        steps = list(iterator)
    _, result = _hook_choice(steps)
    np.testing.assert_array_equal(result.best_x, _START)
    assert result.best_R == 1.0
    assert 'starting point is kept' in caplog.text
    # The steps still hold the points that they evaluated
    assert any(len(res.x_history) for _, res in steps[:-1])


def test_start_kept_names_best_step(caplog):
    """The warning names the step with the lowest R, not the last one."""
    # BFGS, starting 0.001 from the minimum, gets closer than CMA-ES
    iterator = _make_iterator(['BFGS', 'CMAES'])
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        steps = list(iterator)
    (bfgs, bfgs_result), (_, cmaes_result), _ = steps
    assert 0.0 < bfgs_result.best_R < cmaes_result.best_R
    tag = f'TLOpt_0_{bfgs.name}_intermediate'
    assert f'POSCAR_{tag}' in caplog.text
    assert f'VIBROCC_{tag}' in caplog.text
    assert 'step 0' in caplog.text


def test_gradient_first_unshifted_start_counts(caplog):
    """The 0.001 shifted point of a gradient step is worse than the start."""
    iterator = _make_iterator(['BFGS'])
    shifted = iterator.suggested_starting_point
    assert not np.array_equal(shifted, _START)
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        steps = list(iterator)
    (_, bfgs_result), (_, start_result) = steps
    assert bfgs_result.best_R > 0.0
    np.testing.assert_array_equal(_hook_choice(steps)[1].best_x, _START)
    np.testing.assert_array_equal(start_result.best_x, _START)
    assert 'starting point is kept' in caplog.text


def test_preoptimized_v0r_belongs_to_the_start():
    """The kept start carries the V0r found by the grid search."""
    v0r = 0.8
    target = np.array([v0r, _START[1]])      # the minimum is the start
    with patch('viperleed_jax.optimization.iterator.get_best_v0r_on_grid',
               return_value=np.array([v0r])):
        iterator = _make_iterator(['CMAES'], target=target,
                                  preoptimize_v0r=True)
    steps = list(iterator)
    assert steps[-1][0].name == 'start'
    np.testing.assert_array_equal(steps[-1][1].best_x, target)
    np.testing.assert_array_equal(_hook_choice(steps)[1].best_x, target)


def test_set_x_does_not_move_the_start():
    """set_x only changes where the next step starts, not the start."""
    iterator = _make_iterator(['CMAES'])
    new_x = np.array([0.1, 0.2])
    iterator.set_x(new_x)
    np.testing.assert_array_equal(iterator.current_x, new_x)
    np.testing.assert_array_equal(iterator.unshifted_starting_point, _START)
    steps = list(iterator)
    np.testing.assert_array_equal(_hook_choice(steps)[1].best_x, _START)


def test_improvement_yields_no_extra_step(caplog):
    """No extra step and no warning if a step beats the start."""
    iterator = _make_iterator(['SLSQP'], target=np.array([0.2, 0.5]))
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        steps = list(iterator)
    assert len(steps) == 1
    assert steps[0][1].best_R < 1e-6
    assert 'kept' not in caplog.text


def test_later_step_starts_from_best_so_far():
    """After a worse step, the next one starts from the start."""
    iterator = _make_iterator(['CMAES', 'SLSQP'])
    (_, cma), (_, slsqp), _ = list(iterator)
    assert cma.best_R > 0.0
    # SLSQP did not leave the start (minimum there), as it began there
    np.testing.assert_array_equal(slsqp.best_x, _START)


@pytest.mark.parametrize('second', ('SLSQP', 'LBFGSB'))
def test_next_step_starts_from_clipped_best_so_far(second):
    """A step that beat the start hands its clipped best to the next one."""
    target = np.array([1.4, 0.5])      # outside the limits
    start = np.array([0.5, 0.5])
    iterator = _make_iterator(['BFGS', second], target=target, start=start)
    iterator.rpars.vlj_algo_settings['LBFGSB'] = {'grad': True}
    first_calls = []
    calc_R = iterator.calculator.R
    iterator.calculator.R = lambda x: first_calls.append(x.copy()) or calc_R(x)
    steps = iter(iterator)
    _, first = next(steps)
    n_first = len(first_calls)
    np.testing.assert_allclose(first.best_x, [1.0, 0.5], atol=1e-3)
    assert first.best_R < calc_R(start)
    next(steps)
    # The next step evaluates its starting point first: the clipped best
    # of the first step, neither the start nor the unclipped point
    second_start = first_calls[n_first]
    np.testing.assert_array_equal(second_start, first.best_x)
    assert np.all((second_start >= 0.0) & (second_start <= 1.0))
    assert not np.array_equal(second_start, start)


@pytest.mark.parametrize('grad', (True, False), ids=('grad', 'grad-free'))
def test_bfgs_minimum_outside_limits(grad, caplog):
    """The R of the result belongs to the clipped parameters."""
    target = np.array([1.4, 0.5])
    iterator = _make_iterator(['BFGS'], target=target, grad=grad,
                              start=np.array([0.5, 0.5]))
    calc_R = iterator.calculator.R
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        steps = list(iterator)
    (_, result), = steps
    assert np.all((result.best_x >= 0.0) & (result.best_x <= 1.0))
    assert result.best_R == calc_R(result.best_x)
    np.testing.assert_allclose(result.best_x, [1.0, 0.5], atol=1e-3)
    if grad:    # BFGS has no limits: the lowest R it found is outside
        assert 'out-of-bounds' in caplog.text
        assert result.best_R > np.nanmin(result.R_history)


def test_selected_result_survives_file(tmp_path):
    """The selected result is stored in the history file."""
    history = OptimizationHistory()
    history.add_step([1.2, 0.5], R=0.0)
    history.select_result([1.0, 0.5], 0.04)
    history.write_to_file(tmp_path / 'h.npz')
    loaded = OptimizationHistory.load_from_file(tmp_path / 'h.npz')
    np.testing.assert_array_equal(loaded.best_x, [1.0, 0.5])
    assert loaded.best_R == 0.04


def test_gradient_step_after_worse_step_is_shifted():
    """A gradient step that would start at the start is shifted."""
    iterator = _make_iterator(['CMAES', 'BFGS'])
    starts = []
    calc_R = iterator.calculator.R
    iterator.calculator.R = lambda x: starts.append(x.copy()) or calc_R(x)
    steps = list(iterator)
    assert steps[-1][0].name == 'start'
    # The first evaluation of the BFGS step is its starting point
    bfgs_start = next(x for x in starts[-200:] if not np.array_equal(x, _START)
                      and np.max(np.abs(x - _START)) <= 0.0011)
    np.testing.assert_allclose(np.abs(bfgs_start - _START), 0.001)
    np.testing.assert_array_equal(steps[-1][1].best_x, _START)


def _process(best_x, names, optimizer_class, caplog):
    """Run _process_result for a fake result and return the warnings."""
    from viperleed_jax.optimization.optimizer import (  # noqa: PLC0415
        CMAESOptimizer,
    )
    best_x = np.asarray(best_x, dtype=float)
    iterator = _make_iterator(['CMAES'], target=np.full(len(best_x), 0.5),
                              start=np.full(len(best_x), 0.5))
    iterator.parameter_names = names
    iterator._best_x, iterator._best_R = np.full(len(best_x), 0.5), 1.0
    optimizer_class = optimizer_class or CMAESOptimizer
    iterator._done_optimizers = [MagicMock(spec=optimizer_class)]
    result = MagicMock(best_x=best_x, best_R=0.5)
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        iterator._process_result(result)
    return [r.getMessage() for r in caplog.records]


def test_close_to_bounds_names_parameters(caplog):
    """The CMA-ES warning names the parameters and the limit."""
    msgs = _process([0.05, 0.5, 0.95], ['a', 'b', 'c'], None, caplog)
    assert msgs == ['Parameter(s) close to the bounds: a (lower), c (upper)']


def test_no_close_to_bounds_warning(caplog):
    """Parameters well inside the limits give no warning."""
    assert _process([0.2, 0.5, 0.8], ['a', 'b', 'c'], None, caplog) == []


def test_close_to_bounds_only_for_cmaes(caplog):
    """Other optimizers do not give the CMA-ES warning."""
    from viperleed_jax.optimization.optimizer import (  # noqa: PLC0415
        SLSQPOptimizer,
    )
    assert _process([0.05, 0.5], ['a', 'b'], SLSQPOptimizer, caplog) == []


def test_close_to_bounds_is_capped(caplog):
    """Many parameters do not flood the log."""
    n = 30
    msgs = _process([0.0] * n, [f'p{i}' for i in range(n)], None, caplog)
    assert len(msgs) == 1
    assert 'p9 (lower), and 20 more' in msgs[0]
    assert 'p10' not in msgs[0]


def test_names_at_limits_keep_both_limits(caplog):
    """The cap on the names does not hide a whole limit."""
    n_lower = 12
    names = [f'p{i}' for i in range(n_lower + 1)]
    msgs = _process([-0.1] * n_lower + [1.1], names, None, caplog)
    assert 'p12 (upper)' in msgs[0]
    assert 'p8 (lower)' in msgs[0]
    assert 'p9 (lower)' not in msgs[0]
    assert 'and 3 more' in msgs[0]


def test_out_of_bounds_names_parameters(caplog):
    """The out-of-limits warning names the parameters and the limit."""
    msgs = _process([-0.2, 0.5, 1.3], ['a', 'b', 'c'], None, caplog)
    assert len(msgs) == 2
    assert 'out-of-bounds values: a (lower), c (upper).' in msgs[0]
    assert msgs[1] == 'Parameter(s) close to the bounds: a (lower), c (upper)'
