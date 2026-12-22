"""Module optimization.iterator."""

__authors__ = ('Alexandra Mia Imre (@alexmiame)',)
__created__ = '2025-07-04'

from types import SimpleNamespace

import numpy as np
from viperleed.calc import LOGGER as logger

from viperleed_jax import optimization
from viperleed_jax.analysis.optimization_history import OptimizationHistory
from viperleed_jax.utils import get_best_v0r_on_grid

_MAX_NAMES_AT_LIMITS = 10  # parameter names listed in a warning
# normalized values that count as close to a bound after CMA-ES
_NEAR_LOWER, _NEAR_UPPER = 0.1, 0.9


class OptimizerIterator:
    """An iterator for managing multiple optimization algorithms in sequence.

    Each step yields (optimizer, result). Every result keeps the best
    structure of its own optimizer. Later steps start from the best structure
    found so far, which can be the starting point itself.
    If no step ends with an R factor below the one of the starting point, one
    more pair is yielded after the last step: its optimizer is named 'start',
    and its result is the starting point alone. A caller that takes the
    result with the lowest R therefore keeps the starting point.
    """

    def __init__(self, rpars, calculator, starting_x=None):
        """
        Initialize the optimizer iterator with the required parameters.

        :param rpars: The run parameters object containing configuration.
        :param calculator: The calculator object to be used for optimization.
        """
        self.rpars = rpars
        self.calculator = calculator
        self.parameter_names = calculator.parameter_space.get_parameter_names()
        self._cholesky = None # default to None
        self._upcoming_optimizers = self.rpars.VLJ_ALGO.copy()
        self._done_optimizers = []
        self._unshifted_start = None
        self._start_R = None   # evaluated when the first step runs
        self._best_x = None    # best structure so far, includes the start
        self._best_R = None
        # (name, best_R) of each step that was run
        self._steps = []
        self._start_yielded = False

        self._DISPATCH = {
            'CMAES': self._get_cmaes_optimizer,
            'SLSQP': self._get_slsqp_optimizer,
            'BFGS': self._get_bfgs_optimizer,
            'LBFGSB': self._get_lbfgsb_optimizer,
        }

        if starting_x is not None:
            self.set_x(starting_x)
            self._unshifted_start = self._current_x.copy()
        else:
            # If no starting point is provided, use the suggested starting point
            # based on the first optimizer in the sequence.
            logger.debug(
                'No starting point provided. Using suggested starting point.'
            )
            self._current_x = self.suggested_starting_point


        if not all(opt in self._DISPATCH for opt in self._upcoming_optimizers):
            msg = (
                f"Invalid optimizer(s) specified: {self._upcoming_optimizers}. "
                f"Valid options are: {list(self._DISPATCH.keys())}."
            )
            raise ValueError(msg)

    def set_x(self, x):
        """Set the parameter vector used as input for the next optimization.

        This does not change the starting point that is kept if no
        step improves on it: that stays at the reference point.
        """
        try:
            x = np.asarray(x, dtype=float)
        except ValueError as e:
            raise ValueError(
                "The input 'x' must be convertible to a float array."
            ) from e
        if x.shape != (self.calculator.n_free_parameters,):
            msg = (
                f"The input 'x' must have shape "
                f"({self.calculator.n_free_parameters},)."
            )
            raise ValueError(msg)
        self._current_x = x

    @property
    def scheduled_gradients(self):
        """Return True if any optimizer in the sequence uses gradients."""
        return any(
            isinstance(self._DISPATCH[opt](),
                       optimization.optimizer.GradOptimizer)
            for opt in self._upcoming_optimizers
        )

    @property
    def current_x(self):
        """Return the current point in the optimization process."""
        return self._current_x

    @property
    def cholesky(self):
        """If enabled and available, return the Cholesky factor."""
        if not self.rpars.VLJ_CONFIG['precondition']:
            return None
        return self._cholesky

    @property
    def unshifted_starting_point(self):
        """Return the reference point (with the preoptimized V0r)."""
        if self._unshifted_start is None:
            center = self.calculator.parameter_space.reference_parameters()
            if self.rpars.VLJ_CONFIG['preoptimize_v0r']:
                best_v0r_param = get_best_v0r_on_grid(
                    self.calculator, parameters=center
                )
                center = np.concatenate([best_v0r_param, center[1:]])
            self._unshifted_start = np.array(center, dtype=float)
        return self._unshifted_start.copy()

    @property
    def suggested_starting_point(self):
        """Return a suggested starting point for the iterator.

        If the first optimizer uses gradients, we want to start slightly away
        from the reference calculation. Therefore we want to apply a small
        perturbation because the calculation of gradients may be masked/zeroed
        out at the center point for geometric parameters due to numerical
        issues.
        If the first optimizer does not use gradients, simply return the
        reference point.
        """
        first_optimizer = self._DISPATCH[self._upcoming_optimizers[0]]()
        center = self.unshifted_starting_point
        if isinstance(first_optimizer, optimization.optimizer.GradOptimizer):
            center = self._shifted(center)
        return center

    def _shifted(self, x):
        """Return x with the small perturbation for gradient optimizers."""
        pattern = np.array([0.001, -0.001])
        offset = np.tile(pattern, self.calculator.n_free_parameters // 2 + 1)
        return x + offset[: self.calculator.n_free_parameters]

    def __iter__(self):
        """Return the iterator object itself."""
        return self

    def __next__(self):
        """Run the next part of the optimizer sequence and return the result.

        Raises
        ------
            StopIteration: If there are no more optimizers to iterate over.
        """
        if not self._upcoming_optimizers:
            if self._start_yielded or self._steps_improved_on_start():
                raise StopIteration
            return self._keep_start()

        if self._start_R is None:
            # The starting point is a candidate, too
            # (a NaN R counts as infinite)
            self._best_x = self.unshifted_starting_point
            self._start_R = self._best_R = np.nan_to_num(
                float(self.calculator.R(self._best_x)), nan=np.inf
            )

        # get the next optimizer from the list
        optimizer_name = self._upcoming_optimizers.pop(0)
        optimizer = self._DISPATCH[optimizer_name]()

        # run the optimizer with the current parameter vector
        logger.debug(f'Running optimizer: {optimizer_name}.')
        x0 = self._current_x
        if (
            self._steps
            and isinstance(optimizer, optimization.optimizer.GradOptimizer)
            and np.array_equal(x0, self.unshifted_starting_point)
        ):
            # Gradients at the reference point can be degenerate
            x0 = self._shifted(x0)
        result = optimizer(x0)
        self._done_optimizers.append(optimizer)
        self._process_result(result)

        return optimizer, result

    def _steps_improved_on_start(self):
        """Return whether any step ended below the R of the start."""
        return any(R < self._start_R for _, R in self._steps)

    def _keep_start(self):
        """Warn, and return the pair for keeping the starting point.

        The names of the files that the warning mentions are the convention
        of the caller, which writes the best structure of each step as
        POSCAR_TLOpt_<step>_<optimizer name>_intermediate and
        VIBROCC_TLOpt_<step>_<optimizer name>_intermediate, and the points
        it evaluated to TLOpt_<step>_<optimizer name>_history.npz. A step
        that ties with the start has the start as its best structure.
        """
        self._start_yielded = True
        finite = [
            (R, i) for i, (_, R) in enumerate(self._steps) if not np.isnan(R)
        ]
        if finite:
            best_R, i = min(finite)
            name = self._steps[i][0]
            tag = f'TLOpt_{i}_{name}_intermediate'
            msg = (
                f'No optimization step improved on the starting point '
                f'(R = {self._start_R:.4f}). '
            )
            if best_R == self._start_R:
                msg += (
                    f'The best R found (step {i}, {name}) ties with the '
                    'start. The starting point is kept as the result. The '
                    f'files POSCAR_{tag} and VIBROCC_{tag} show the start; '
                    f'the points that step {i} evaluated are in '
                    f'TLOpt_{i}_{name}_history.npz.'
                )
            else:
                msg += (
                    f'The best R found was {best_R:.4f} (step {i}, {name}). '
                    'The starting point is kept as the result. The worse '
                    f'structure is in the files POSCAR_{tag} and '
                    f'VIBROCC_{tag}.'
                )
        else:
            msg = (
                f'No optimization step returned a valid R factor. The '
                f'starting point (R = {self._start_R:.4f}) is kept as the '
                f'result.'
            )
        logger.warning(msg)

        history = OptimizationHistory(algorithm='start')
        history.add_step(self.unshifted_starting_point, R=self._start_R)
        history.mark_complete(message='Starting point kept.')
        history.add_metadata(parameter_names=self.parameter_names)
        return SimpleNamespace(name='start'), history


    def _process_result(self, result):
        """
        Carry over any necessary information from the previous optimizer. If
        any values are outside the bounds, they will be projected to the
        bounds.
        """
        best_x = result.best_x
        if np.any((best_x < 0.0) | (best_x > 1.0)):
            names = self._names_at_limits(best_x < 0.0, best_x > 1.0)
            logger.warning(
                f'Optimization returned out-of-bounds values: {names}. They '
                'will be projected to bounds before proceeding.'
            )
            # The R factor belongs to the clipped parameters, which are
            # the ones that get used.
            best_x = np.clip(best_x, 0.0, 1.0)
            result.select_result(best_x, self.calculator.R(best_x))

        start_x = self.unshifted_starting_point
        if result.best_R == self._start_R and np.any(best_x != start_x):
            # A tie with the start is no improvement: the start is the
            # result of the step, as for a caller that takes the first
            # result with the lowest R. The history keeps what was computed.
            result.select_result(start_x, self._start_R)
            best_x = start_x

        last_optimizer = self._done_optimizers[-1]

        # the next optimizer starts from the best structure so far
        self._steps.append((last_optimizer.name, result.best_R))
        if result.best_R < self._best_R:
            self._best_x, self._best_R = best_x, result.best_R
        self._current_x = self._best_x.copy()

        if isinstance(last_optimizer, optimization.optimizer.CMAESOptimizer):
            near_low, near_high = best_x < _NEAR_LOWER, best_x > _NEAR_UPPER
            if near_low.any() or near_high.any():
                names = self._names_at_limits(near_low, near_high)
                logger.warning(f'Parameter(s) close to the bounds: {names}')

        # store the parameter names from the calculator
        result.add_metadata(parameter_names=self.parameter_names)

        # store the Cholesky factor if the last optimizer was CMA-ES
        if isinstance(last_optimizer, optimization.optimizer.CMAESOptimizer):
            self._cholesky = result.cholesky
            logger.debug(
                'Carrying over Cholesky factor from CMA-ES optimization.'
            )

    def _names_at_limits(self, at_lower, at_upper):
        """Return a one-line list of the parameters at the limits.

        At most _MAX_NAMES_AT_LIMITS names are listed, and the rest is
        summarized. If both limits have names, each of them is listed
        with at least one.

        Parameters
        ----------
        at_lower, at_upper : numpy.ndarray
            Boolean masks of the parameters at the lower/upper limit.
        """
        cap = _MAX_NAMES_AT_LIMITS
        lower = [f'{self.parameter_names[i]} (lower)'
                 for i in np.flatnonzero(at_lower)]
        upper = [f'{self.parameter_names[i]} (upper)'
                 for i in np.flatnonzero(at_upper)]
        n_upper = min(len(upper), max(cap - len(lower), cap // 2))
        n_lower = min(len(lower), cap - n_upper)
        entries = lower[:n_lower] + upper[:n_upper]
        n_more = len(lower) + len(upper) - len(entries)
        if n_more:
            entries.append(f'and {n_more} more')
        return ', '.join(entries)

    def _get_cmaes_optimizer(self):
        logger.debug('Preparing CMA-ES optimizer.')
        return optimization.optimizer.CMAESOptimizer(
            fun=self.calculator.R,
            n_generations=self.rpars.vlj_algo_settings['CMAES']['max_gens'],
            pop_size=self.rpars.vlj_algo_settings['CMAES']['pop'],
            ftol=self.rpars.vlj_algo_settings['CMAES']['ftol'],
            convergence_gens=self.rpars.vlj_algo_settings['CMAES'][
                'convergence_gens'
            ],
            log_level=int(self.rpars.LOG_LEVEL),
        )

    def _get_slsqp_optimizer(self):
        logger.debug('Preparing SLSQP optimizer.')
        if self.rpars.vlj_algo_settings['SLSQP']['grad']:
            return optimization.optimizer.SLSQPOptimizer(
                fun=self.calculator.R,
                grad=self.calculator.grad_R,
                cholesky=self.cholesky,
            )

        # otherwise, use the gradient-free SLSQP optimizer
        return optimization.optimizer.GradFreeSLSQPOptimizer(
            fun=self.calculator.R,
            cholesky=self.cholesky,
        )

    def _get_bfgs_optimizer(self):
        logger.debug('Preparing BFGS optimizer.')
        if self.rpars.vlj_algo_settings['BFGS']['grad']:
            return optimization.optimizer.BFGSOptimizer(
                fun=self.calculator.R,
                grad=self.calculator.grad_R,
                cholesky=self.cholesky,
            )
        return optimization.optimizer.GradFreeBFGSOptimizer(
            fun=self.calculator.R,
            cholesky=self.cholesky,
        )

    def _get_lbfgsb_optimizer(self):
        logger.debug('Preparing L-BFGS-B optimizer.')
        # Callers without L-BFGS-B settings: use the defaults
        settings = self.rpars.vlj_algo_settings.get('LBFGSB', {})
        if settings.get('grad', True):
            return optimization.optimizer.LBFGSBOptimizer(
                fun=self.calculator.R,
                grad=self.calculator.grad_R,
                cholesky=self.cholesky,
            )
        return optimization.optimizer.GradFreeLBFGSBOptimizer(
            fun=self.calculator.R,
            cholesky=self.cholesky,
        )
