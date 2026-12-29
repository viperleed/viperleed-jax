"""Module optimization."""

__authors__ = (
    'Paul Haidegger (@PaulHai7)',
    'Alexandra M. Imre (@alexmiame)',
)
__created__ = '2024-11-20'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'


from abc import ABC, abstractmethod
import warnings

import numpy as np
import tqdm
from clinamen2.cmaes.params_and_state import (
    create_sample_from_state,
    create_update_algorithm_state,
)
from clinamen2.utils.script_functions import cma_setup
from scipy.optimize import minimize

from viperleed.calc import LOGGER as logger
from viperleed.calc.lib.time_utils import ExpiringTimer

from viperleed_jax.analysis.optimization_history import OptimizationHistory

_LOCAL_FTOL = 1e-8  # default ftol of the local (SLSQP, L-BFGS-B) optimizers


class EarlyStopper:
    """Helper class to enforce the ftol condition."""

    def __init__(self, ftol=1e-6):
        self.ftol = ftol
        self.prev_val = None

    def __call__(self, intermediate_result):
        """Stop the optimizer if the function value changed by less than ftol.

        The change is relative to the previous value, or absolute if that is
        smaller than one.

        Raises
        ------
        StopIteration
            If the change is below ftol. Tells SciPy to stop.
        """
        val = intermediate_result.fun
        if self.prev_val is not None:
            rel_change = abs(self.prev_val - val) / max(1.0, abs(self.prev_val))
            if rel_change < self.ftol:
                raise StopIteration('Function value change below ftol.')
        self.prev_val = val


class Optimizer(ABC):
    """Base class for all the optimizers.

    Parameters
    ----------
        fun: Objective function
    """

    use_early_stopper = False

    def __init__(self, fun, name):
        self.fun = fun
        self.fun_history = []
        self._name = name

    @property
    def name(self):
        """Return the name of the optimizer."""
        return self._name

    @abstractmethod
    def _uses_grad(self):
        """Whether the optimizer uses gradients."""

    @abstractmethod
    def __call__(self):
        """Start the optimization."""

    @abstractmethod
    def _start_message(self):
        """Return the start message for the optimizer."""

    def _end_message(self, result):
        """Return the end message for the optimizer."""
        result_txt = result.__repr__()
        msg = 'Optimization terminated.\n'
        # add tabulation to the result text
        msg += '\t' + result_txt.replace('\n', '\n\t')
        return msg


class GradOptimizer(Optimizer):
    """Class for optimizers that use a gradient.

    Parameters
    ----------
        fun: Objective function to be optimized.
        grad: Gradient of the objective function.
        fun_and_grad: Function value and gradient together. This approach
            is faster, but it only makes sense, if they are always or almost
            always computed together (e.g., in L-BFGS-B). Avoid using it when
            having a lot function calls without the gradient (e.g., in SLSQP).
    """

    _uses_grad = True

    def __init__(self, fun, name, grad=None, fun_and_grad=None):
        if grad is None and fun_and_grad is None:
            raise ValueError(
                'At least one of grad or fun_and_grad must be set.'
            )
        self.fun = fun
        # Use the provided gradient or derive it from fun_and_grad
        self.grad = (
            grad if grad is not None else (lambda arg: fun_and_grad(arg)[1])
        )
        self.fun_and_grad = (
            fun_and_grad
            if fun_and_grad is not None
            else (lambda arg: (fun(arg), grad(arg)))
        )
        super().__init__(fun=fun, name=name)
        self.current_fun = 0
        self.current_grad = 0


class NonGradOptimizer(Optimizer):
    """Class for optimizers that do not use gradients."""

    _uses_grad = False

    def __init__(self, fun, name):
        self.fun = fun
        super().__init__(fun=fun, name=name)


# Smallest per-parameter scale of the SciPy optimizers (see
# SciPyOptimizerBase._set_cholesky_related), in units of the
# normalized parameters
_MIN_SCALE = 1e-2


class SciPyOptimizerBase:
    """Shared logic for SciPy-based optimizers (grad and non-grad)."""

    @abstractmethod
    def method(self):
        """The optimization method name (e.g. 'L-BFGS-B')."""

    @abstractmethod
    def use_bounds(self):
        """Wether to use bounds."""

    def __init__(
        self, bounds=None, ftol=1e-6, maxiter=1000, cholesky=None, **kwargs
    ):
        self.bounds = bounds
        self.options = {
            'ftol': ftol,
            'maxiter': maxiter,
            **kwargs,
        }
        self.cholesky = cholesky  # transformation matrix

    def _set_cholesky_related(self, x0):
        """Set up the diagonal preconditioning for starting point x0.

        The optimizer works in coordinates y with x = x0 + y / s. With
        a Cholesky factor L of the CMA-ES covariance (C = L L^T), s is
        the per-parameter standard deviation sqrt(diag(C)), otherwise 1.
        A diagonal scaling maps the bounding box of x to a box in y
        that contains y = 0, so the bounds stay plain bounds and the
        optimizer starts at x0. A standard deviation below _MIN_SCALE
        is raised to it, so a collapsed CMA-ES direction cannot make
        the optimizer stall. (A full transformation with L would
        turn the box into a parallelepiped, which bounds cannot
        describe.)
        """
        if self.cholesky is None:
            self._scale = np.ones(len(x0))
            return
        cholesky = np.asarray(self.cholesky)
        std = np.sqrt(np.sum(cholesky**2, axis=1))
        # SLSQP stops at its start, reporting success, when a scale
        # is 1e-4 or smaller. Hence the floor.
        self._scale = np.where(std > 0, np.maximum(std, _MIN_SCALE), 1.0)

    def transform_bounds(self, x0):
        """Return the bounds in the coordinates y of the optimizer."""
        bounds = [(0, 1)] * len(x0) if self.bounds is None else self.bounds
        x_min, x_max = np.array(bounds).T
        # The scale is positive: the transformed bounds keep their order
        return list(zip(self._scale * (x_min - x0), self._scale * (x_max - x0)))

    def transform_x(self, y, x0):
        """Convert the optimizer coordinates `y` to parameters x."""
        return x0 + y / self._scale

    def transform_grad(self, grad_x):
        """Convert a gradient with respect to x to one with respect to y."""
        return grad_x / self._scale

    def _warn_if_stalled(self, result):
        """Log a warning if the optimizer did at most one iteration."""
        if result.nit > 1:
            return
        logger.warning(
            f'{self.method} stopped after {result.nit} iteration(s) '
            f'({result.message}). Its result is at or next to its start '
            'point. Check that the objective function is not flat or '
            'NaN there.'
        )

    def _start_message(self):
        return (
            f'Starting SciPy optimization using {self.method}...\n'
            f'\tUsing gradients:\t{self._uses_grad}\n'
            f'\tPreconditioned:\t{self.cholesky is not None}\n'
            f'\tftol:\t\t{self.options["ftol"]}\n'
            f'\tmaxiter:\t{self.options["maxiter"]}\n'
        )


class SciPyNonGradOptimizer(SciPyOptimizerBase, NonGradOptimizer):
    """Base class for SciPy optimizers without a user-supplied gradient.

    Subclasses set the SciPy method, and may set `jac_strategy` to a
    finite-difference scheme for methods that need a gradient.

    Parameters
    ----------
    fun : callable
        Objective function.
    bounds : sequence of tuple, optional
        Lower and upper bound of each parameter. By default (0, 1).
    cholesky : numpy.ndarray, optional
        Cholesky factor of the CMA-ES covariance, used to scale the
        parameters. By default, they are not scaled.
    **kwargs
        Further options, e.g., `ftol` and `maxiter`.
    """

    jac_strategy = None

    def __init__(self, fun, bounds=None, cholesky=None, **kwargs):
        NonGradOptimizer.__init__(self, fun, name=self.method)
        SciPyOptimizerBase.__init__(
            self, name=self.method, bounds=bounds, cholesky=cholesky, **kwargs
        )

    def __call__(self, x0):
        """Minimize the objective function, starting from `x0`.

        Parameters
        ----------
        x0 : numpy.ndarray
            The normalized start parameters.

        Returns
        -------
        OptimizationHistory
            All function evaluations, and the final message.
        """
        self._set_cholesky_related(x0)
        logger.info(self._start_message())
        opt_history = OptimizationHistory()

        def _fun(y):
            x = self.transform_x(y, x0)
            val = self.fun(x)
            opt_history.add_step(x, R=val, grad_R=None)
            return val

        y0 = np.zeros_like(x0)
        bounds = self.transform_bounds(x0)

        result = minimize(
            fun=_fun,
            x0=y0,
            method=self.method,
            tol=self.options['ftol'],
            callback=EarlyStopper(ftol=self.options['ftol'])
            if self.use_early_stopper
            else None,
            jac=self.jac_strategy,
            bounds=bounds if self.use_bounds else None,
            options=self.options,
        )
        opt_history.mark_complete(
            message=result.message,
            nit=result.nit,
            success=result.success,
        )
        self._warn_if_stalled(result)

        if result.message == 'Inequality constraints incompatible':
            msg = (
                'SciPy optimization failed reporting incompatible inequality '
                'constraints. This is misleading, as the optimizer in '
                'viperleed_jax is not using any such constraints. Rather, this '
                'is usually caused by the objective function (the R factor) or '
                'its gradient returning NaN or Inf values. Check the '
                'history of the optimization (result.history).'
            )
            logger.error(msg)

        logger.info(self._end_message(opt_history))
        return opt_history


class SciPyGradOptimizer(SciPyOptimizerBase, GradOptimizer):
    """Base class for SciPy optimizers that use a gradient.

    Parameters
    ----------
    fun : callable
        Objective function.
    grad : callable, optional
        Gradient of `fun`. Required if `fun_and_grad` is not given.
    fun_and_grad : callable, optional
        Function that returns the value and the gradient of `fun`.
    bounds : sequence of tuple, optional
        Lower and upper bound of each parameter. By default (0, 1).
    grad_damp_factor : optional
        Deprecated, has no effect.
    cholesky : numpy.ndarray, optional
        Cholesky factor of the CMA-ES covariance, used to scale the
        parameters. By default, they are not scaled.
    **kwargs
        Further options, e.g., `ftol` and `maxiter`.
    """

    def __init__(
        self,
        fun=None,
        grad=None,
        fun_and_grad=None,
        bounds=None,
        grad_damp_factor=None,
        cholesky=None,
        **kwargs,
    ):
        GradOptimizer.__init__(
            self, fun=fun, name=self.method, grad=grad, fun_and_grad=fun_and_grad)
        SciPyOptimizerBase.__init__(
            self, bounds=bounds, cholesky=cholesky, **kwargs
        )
        if grad_damp_factor is not None:
            warnings.warn(
                'grad_damp_factor is deprecated and has no effect: the '
                'gradient is never damped, and the stop amount is ftol.',
                DeprecationWarning,
                stacklevel=3,
            )

    def __call__(self, x0):
        """Minimize the objective function, starting from `x0`.

        Parameters
        ----------
        x0 : numpy.ndarray
            The normalized start parameters.

        Returns
        -------
        OptimizationHistory
            All function evaluations, and the final message.
        """
        self._set_cholesky_related(x0)
        logger.info(self._start_message())
        opt_history = OptimizationHistory(algorithm=self.method)

        def _fun(y):
            x = self.transform_x(y, x0)
            val = self.fun(x)
            opt_history.add_step(x, R=val, grad_R=None)
            return val

        def _grad(y):
            x = self.transform_x(y, x0)
            g = self.grad(x)
            opt_history.add_step(x, R=None, grad_R=g)
            return self.transform_grad(g)

        def _fun_and_grad(y):
            x = self.transform_x(y, x0)
            f, g = self.fun_and_grad(x)
            opt_history.add_step(x, R=f, grad_R=g)
            return f, self.transform_grad(g)

        # Transform initial guess
        y0 = np.zeros_like(x0)
        # get transformed bounds
        bounds = self.transform_bounds(x0)
        use_combined = getattr(self, 'combined_fun_and_grad', False)

        result = minimize(
            fun=_fun_and_grad if use_combined else _fun,
            x0=y0,
            method=self.method,
            tol=self.options['ftol'],
            jac=True if use_combined else _grad,
            callback=EarlyStopper(ftol=self.options['ftol'])
            if self.use_early_stopper
            else None,
            bounds=bounds if self.use_bounds else None,
            options=self.options,
        )
        opt_history.mark_complete(
            message=result.message,
            nit=result.nit,
            success=result.success,
        )
        self._warn_if_stalled(result)
        logger.info(self._end_message(opt_history))
        return opt_history


class LBFGSBOptimizer(SciPyGradOptimizer):
    """Class for setting up the L-BFGS-B algorithm for local minimization.

    The BFGS algorithm uses the BFGS approximation of the Hessian, which is
    always positive definite. Gradients and Hessians (approximation) are used to
    determine the search direction. A line search is performed along this
    direction, which must satisfy the Wolfe conditions. These conditions provide
    an upper and lower limit for the step size, and one condition also ensures
    that the function value monotonically decreases for each iteration.

    Parameters
    ----------
        fun_and_grad: Function value and gradient together. This approach
            is faster, but it only makes sense, if they are always or almost
            always computed together (e.g., in L-BFGS-B). Avoid using it when
            having a lot function calls without the gradient (e.g., in SLSQP).
        bounds: Since the parameters are normalized, all bounds are by default
            set to [0,1].
        ftol: Convergence condition that sets a lower limit on the relative
            reduction in function value between two iterations. The default
            is the same as for SLSQP. On the Ag(100) test system, 1e-5 to
            1e-9 all end at the SLSQP result within 1e-6 in R, with 11 to
            14 function and gradient evaluations after CMA-ES. A small
            value is safer on an ill-conditioned R factor, where a large
            ftol can stop far from the minimum.
        maxiter: Maximal number of iterations for the algorithm. Usually, the
            algorithm stops earlier due to convergence.
    """

    method = 'L-BFGS-B'
    use_bounds = True
    combined_fun_and_grad = True

    def __init__(
        self,
        fun=None,
        grad=None,
        fun_and_grad=None,
        bounds=None,
        grad_damp_factor=None,  # deprecated, no effect
        ftol=_LOCAL_FTOL,
        **kwargs,
    ):
        super().__init__(
            fun=fun,
            grad=grad,
            fun_and_grad=fun_and_grad,
            bounds=bounds,
            grad_damp_factor=grad_damp_factor,
            ftol=ftol,
            **kwargs,
        )
        self.bounds = bounds
        self.options['maxcor'] = 20


class SLSQPOptimizer(SciPyGradOptimizer):
    """Class for setting up the SLSQP algorithm for local minimization.

    The SLSQP algorithm uses a quadratic approximation of the Lagrangian to
    include equality constraints. Inequality constraints are incorporated by
    defining active and passive sets, as well as an upper limit of the step
    size. For the Hessian, the BFGS approximation is used, and the line search
    cannot satisfy the Wolfe conditions.

    Parameters
    ----------
        fun: Objective function.
        grad: Gradient of the objective function.
        bounds: Since the parameters are normalized, all bounds are by default
            set to [0,1].
        grad_damp_factor: Deprecated, has no effect. It no longer damps the
            gradient that SLSQP uses.
        ftol: SLSQP stops when the R factor changes by less than ftol
            (absolute) in one iteration. On an ill-conditioned R factor,
            the first iteration can change R by less than 1e-5, so a
            larger value can stop SLSQP far from the minimum.
    """

    method = 'SLSQP'
    combined_fun_and_grad = False

    def __init__(
        self,
        fun=None,
        grad=None,
        fun_and_grad=None,
        bounds=None,
        grad_damp_factor=None,  # deprecated, no effect
        ftol=_LOCAL_FTOL,
        **kwargs,
    ):
        super().__init__(
            fun=fun,
            grad=grad,
            fun_and_grad=fun_and_grad,
            bounds=bounds,
            grad_damp_factor=grad_damp_factor,
            ftol=ftol,
            **kwargs,
        )
        self.bounds = bounds


class CMAESOptimizer(NonGradOptimizer):
    """Class for setting up the CMA-ES optimizer for global exploration.

    In each evolution, a number of individuals are drawn from a distribution,
    and the distribution is updated based on the function values of the
    individuals. For the normalized vector, a step size of 0.5 showed very
    good results. A population size of 30 for 33 dimensions has proven
    successful. However, the population size should increase with the number
    of dimensions (not linearly, but more logarithmically). For such a large
    step size, 100-200 generations have shown great success.

    Parameters
    ----------
        fun: Objective function.
        pop_size: Number of individuals in each generation.
        n_generations: Maximum number of generations to be performed.
        step_size: The standard deviation in the initial step and a
            parameter for how much the algorithm should focus on exploring.
            Default is 0.5.
        ftol: Convergence condition on the standard deviation of the minimum
            function value of the last `convergence_gens` generations.
        convergence_gens: Number of generations to consider for the ftol
            convergence condition.
        log_level: Defines verbosity of the output. Passed through from
            rp.LOG_LEVEL, but converted to int.
    """

    def __init__(
        self,
        fun,
        pop_size,
        n_generations,
        step_size=0.5,
        ftol=5e-3,
        convergence_gens=5,
        log_level=20,
    ):
        self.fun = fun
        self.step_size = step_size
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.ftol = ftol
        self.convergence_gens = convergence_gens
        self.log_level = log_level
        super().__init__(fun=fun, name='CMA-ES')

    def __call__(self, start_point):
        """Start the optimization.

        This function prints a termination message, and the return values
        are explained below.

        Parameters
        ----------
            start_point: Starting point of the algorithm. Usually it start at
                0.5 for each dimension, as this is in the middle of the bounds.

        Returns
        -------
            min_individual: Parameters of the individual with the smallest
                function value.
            message: A message indicating wether the algorithm finished due to
                convergence or reaching the maximum number of generations.
            current_generation: Number of performed generations.
            fun_history: All function values of all generations stored in a
                2D array.
            step_size_history: Step size of each generation stored.
        """
        # Print start message
        logger.info(self._start_message())

        # Initialize history
        opt_history = OptimizationHistory(algorithm='CMA-ES')

        # Set up functions for the algorithm
        parameters, initial_state = cma_setup(
            mean=start_point, step_size=self.step_size, pop_size=self.pop_size
        )
        sample_individuals = create_sample_from_state(parameters)
        update_state = create_update_algorithm_state(parameters=parameters)
        sample_and_evaluate = create_resample_and_evaluate(
            sample_individuals=sample_individuals,
            evaluate_single=self.fun,
        )
        state = initial_state

        loss_min = np.full((self.convergence_gens,), fill_value=10.0)
        termination_message = 'Maximum number of generations reached'
        # Perform the optimization
        gen_range = tqdm.trange(self.n_generations, leave=False)
        log_timer = ExpiringTimer(600)  # log at least once in 10 minutes
        for g in gen_range:
            # Perform one generation
            generation, state, fun_value = sample_and_evaluate(
                state=state, n_samples=parameters.pop_size
            )
            opt_history.add_step(
                x=generation, R=fun_value, step_size=state.step_size
            )
            min_R_convergence_gens = np.min(opt_history.R_history[-1])
            

            # To update the AlgorithmState pass in the sorted generation
            state = update_state(state, generation[np.argsort(fun_value)])
            # check convergence
            i = g % self.convergence_gens
            loss_min[i] = fun_value.min()
            is_converged = np.std(loss_min) < self.ftol
            # log progress
            if log_timer.has_expired() or self.log_level <= 10 or is_converged:
                log_timer.restart()
                # close and re-open tqdm.trange to not have it interfere with 
                #  the logging
                gen_range.close()
                info_msg = (
                    f'Generation {g+1}: R_min = {fun_value.min():.4f}, '
                    f'R_std = {np.std(fun_value):.4f}'
                    )
                if g+1 >= self.convergence_gens:
                    info_msg += (f', {self.convergence_gens}-gen R_min_std = '
                                 f'{np.std(loss_min):.4f}')
                logger.info(info_msg)
                gen_range = tqdm.trange(self.n_generations, leave=is_converged,
                                        initial=g)
            gen_range.set_postfix({'R': f'{min_R_convergence_gens:.4f}'})
            # break if converged
            if is_converged:
                termination_message = (
                    f'Evolution terminated early at generation {g}.'
                )
                break

        # Create result object
        opt_history.mark_complete(
            message=termination_message,
            cholesky=state.cholesky_factor,
            convergence_generations=self.convergence_gens,
            generations_run=g + 1,
        )

        # print the minimum function value in the final generation
        logger.info(self._end_message(opt_history))
        return opt_history

    def _start_message(self):
        """Return the start message for the optimizer."""
        msg = 'Starting CMA-ES optimization...\n'
        msg += f'\tPop. size:\t{self.pop_size}\n'
        msg += f'\tStep size:\t{self.step_size}\n'
        msg += f'\tMax. gens.:\t{self.n_generations}\n'
        msg += f'\tLookback gens.:\t{self.convergence_gens}\n'
        msg += f'\tConv. tol.:\t{self.ftol}\n'
        return msg


def create_resample_and_evaluate(
    sample_individuals,
    evaluate_single,
):
    """Create function that samples a population and evaluates its function.

    Samples that are outside the bounds are partially resampled, which
    means that only the components which are outside are resampled.

    Parameters
    ----------
        sample_individuals: Function that samples a number of individuals from
            a state.
        evaluate_single: Function that returns a tuple containing the loss of
            an individual and additional information in a dictionary (at least
            exception if applicable).

    Returns
    -------
        A function to sample (with resampling) and evaluate a population from a
        state.
    """

    def resample_and_evaluate(
        state,
        n_samples,
        n_attempts=int(1e6),
    ):
        """Sample a population from a state and evaluate the objective function.

        When the resampling number reaches n_attempts an OverflowError is
        raised.

        Parameters
        ----------
            state: State of the previous CMA step.
            n_samples: Number of successfully evaluated individuals to be
                returned.
            n_attempts: Maximum number of attempts to reach n_samples.
                Default is 1e6 to avoid infinite loops.

        Returns
        -------
            tuple containing the following elements:
            - A population of individuals sampled from the AlgorithmState.
            - The new AlgorithmState.
            - An array containing the function value of all passing individuals.
        """
        population = []
        loss = []
        attempts = 0

        # resample and single evaluate individuals
        while attempts <= n_attempts and len(population) < n_samples:
            attempts += 1
            resampled_population, state = sample_individuals(state, n_samples=1)
            while (resampled_population[0] < 0.0).any() or (
                resampled_population[0] > 1.0
            ).any():
                resampled_population2, state = sample_individuals(
                    state, n_samples=1
                )
                condition = np.logical_or(
                    resampled_population[0] > 1, resampled_population[0] < 0
                )
                resampled_population = np.where(
                    condition, resampled_population2, resampled_population
                )
            population.append(resampled_population[0])
            loss.append(evaluate_single(resampled_population[0]))

        if len(population) < n_samples:
            msg = f'Evaluation attempt limit of {n_attempts} reached '
            raise OverflowError(msg)

        return (
            np.asarray(population),
            state,
            np.asarray(loss),
        )

    return resample_and_evaluate


# Further gradient based optimizers


class CGOptimizer(SciPyGradOptimizer):
    """Conjugate-gradient optimizer. Does not use bounds."""

    method = 'CG'
    use_bounds = False


class TNCOptimizer(SciPyGradOptimizer):
    """Truncated-Newton optimizer with bounds."""

    method = 'TNC'
    use_bounds = True


class BFGSOptimizer(SciPyGradOptimizer):
    """BFGS optimizer. Does not use bounds. See also LBFGSBOptimizer."""

    method = 'BFGS'
    use_bounds = False
    use_early_stopper = True


# Further gradient-free optimizers


class GradFreeSLSQPOptimizer(SciPyNonGradOptimizer):
    """SLSQP with finite-difference gradients.

    Parameters
    ----------
        fun: Objective function.
        bounds: Since the parameters are normalized, all bounds are by default
            set to [0,1].
        ftol: SLSQP stops when the R factor changes by less than ftol
            (absolute) in one iteration. As for SLSQPOptimizer, a larger
            value can stop SLSQP far from the minimum of an ill-conditioned
            R factor.
    """

    method = 'SLSQP'
    use_bounds = True
    jac_strategy = '2-point'

    def __init__(
        self, fun, bounds=None, cholesky=None, ftol=_LOCAL_FTOL, **kwargs
    ):
        super().__init__(
            fun, bounds=bounds, cholesky=cholesky, ftol=ftol, **kwargs
        )


class GradFreeBFGSOptimizer(SciPyNonGradOptimizer):
    """BFGS with finite-difference gradients."""

    method = 'BFGS'
    use_bounds = True
    jac_strategy = '2-point'
    use_early_stopper = True


class GradFreeLBFGSBOptimizer(SciPyNonGradOptimizer):
    """L-BFGS-B with finite-difference gradients. See LBFGSBOptimizer."""

    method = 'L-BFGS-B'
    use_bounds = True
    jac_strategy = '2-point'

    def __init__(
        self, fun, bounds=None, cholesky=None, ftol=_LOCAL_FTOL, **kwargs
    ):
        super().__init__(
            fun, bounds=bounds, cholesky=cholesky, ftol=ftol, **kwargs
        )


class PowellOptimizer(SciPyNonGradOptimizer):
    """Powell optimizer, which does not need gradients."""

    method = 'Powell'
    use_bounds = True


class NelderMeadOptimizer(SciPyNonGradOptimizer):
    """Nelder-Mead (simplex) optimizer, which does not need gradients."""

    method = 'Nelder-Mead'
    use_bounds = True
