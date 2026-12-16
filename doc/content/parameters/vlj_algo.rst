.. _vlj_algo:

VLJ_ALGO
========

VLJ_ALGO selects the algorithm or algorithms that ``viperleed-jax`` uses for
the :ref:`tensor-LEED<viperleed:tensor_leed>` optimization. It also sets the
options of each algorithm.

**Default**: VLJ_ALGO = CMAES, SLSQP

**Syntax**:

::

   ! Choose the algorithms
   VLJ_ALGO = CMAES          ! use only the CMA-ES algorithm
   VLJ_ALGO = CMAES, BFGS    ! use CMA-ES first, then BFGS
   VLJ_ALGO = SLSQP          ! use only the SLSQP algorithm

   ! Change the settings of an algorithm
   VLJ_ALGO CMAES = pop 50, gens 100, ftol 1e-4
   VLJ_ALGO SLSQP = grad False

**Acceptable values**: Without a flag, one or two of ``CMAES``, ``SLSQP``, and
``BFGS``, separated by commas. With the name of an algorithm as the flag, one
or more pairs of a setting and its value, separated by commas. The settings of
each algorithm are listed below. Upper and lower case are equivalent.

If you give two algorithms, the optimization has two steps. The second
algorithm starts from the best result of the first one. This way, you can
combine the global search of CMA-ES with the local refinement of a
gradient-based algorithm such as SLSQP or BFGS. The final result is the best
one of both steps. See also the ``precondition`` setting of :ref:`vlj_config`,
which controls whether the second step also uses what CMA-ES has learned
about the shape of the *R*-factor surface.


CMAES
-----

CMA-ES (Covariance Matrix Adaptation Evolution Strategy) is a global
optimization algorithm. It is well suited for noisy problems with many
parameters. ``viperleed-jax`` uses the implementation in the
Clinamen2 library :cite:p:`Clinamen2`.

**Default**: VLJ_ALGO CMAES = pop 30, gens 200, ftol 1e-3, convergence_gens 5

**Syntax**:

::

   VLJ_ALGO CMAES = pop 50, gens 100, ftol 1e-4
   VLJ_ALGO CMAES = gens 400, ftol 1e-5, convergence_gens 10

The available settings are:

-  ``pop``: Population size, i.e., the number of samples per generation.
   A positive integer.
   Alternative names: ``population``, ``pop_size``.

-  ``gens``: Maximum number of generations. The algorithm stops earlier if it
   converges. A positive integer.
   Alternative names: ``max_gens``, ``generations``.

-  ``ftol``: Convergence criterion on the *R* factor. The algorithm stops when
   the standard deviation of the best *R* factors of the last
   ``convergence_gens`` generations is below this value. A positive number.
   Alternative names: ``tol``, ``tolerance``.

-  ``convergence_gens``: The number of generations that are considered for the
   ``ftol`` criterion. An integer, 2 or larger. With 1, CMA-ES always stops
   after the first generation.
   The result of CMA-ES is the best structure of the last ``convergence_gens``
   generations. If an earlier generation contained a better one, it is not used.
   Alternative names: ``lookback``, ``lookback_gens``.


SLSQP
-----

SLSQP (Sequential Least Squares Programming) is a local, gradient-based
optimization algorithm. It is well suited for problems in which the parameters
are limited to a range. ``viperleed-jax`` uses the implementation in
`SciPy <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html>`__.
SLSQP stops when the *R* factor changes by less than 10\ :sup:`−8` in one
iteration, with either value of ``grad``.

**Default**: VLJ_ALGO SLSQP = grad True

The available settings are:

-  ``grad``: Whether gradients are calculated with automatic differentiation.
   ``True`` or ``False``. See the :ref:`note below<vlj_algo_grad>`.
   Alternative names: ``use_grad``, ``gradient``.

-  ``grad_damping``: Deprecated, has no effect. It is still accepted, with a
   warning, and will be removed in a future version.
   Alternative name: ``gradient_damping``.


BFGS
----

BFGS (Broyden–Fletcher–Goldfarb–Shanno) is another local, gradient-based
optimization algorithm. It is well suited for problems with many parameters.
SLSQP calculates the gradient once per iteration. BFGS also calculates it at
each point that it tries on the way. ``viperleed-jax`` uses the implementation
in `SciPy <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-bfgs.html>`__.

BFGS stops when the *R* factor changes by less than 10\ :sup:`−6` in one
iteration, with either value of ``grad``.

BFGS does not know about the limits of the parameter ranges and may leave
them. In this case, the log file contains a warning, and the parameters are set
to the closest limit for the final structure. The *R* factor is not calculated
again for this structure: the *R* factor in the log file, which is also used to
choose the best one of two steps, belongs to the values outside of the limits.
Prefer SLSQP if the best structure may be close to a limit.

**Default**: VLJ_ALGO BFGS = grad True

The available settings are:

-  ``grad``: Whether gradients are calculated with automatic differentiation.
   ``True`` or ``False``. See the :ref:`note below<vlj_algo_grad>`.
   Alternative name: ``use_grad``.

-  ``grad_damping``: Deprecated, has no effect, as for SLSQP.


.. _vlj_algo_grad:

.. note::
   The ``grad`` setting of SLSQP and BFGS can change the speed of the
   optimization a lot. With ``grad True``, the gradients are calculated with
   automatic differentiation. This can be more efficient, but it may need much
   more memory, as intermediate results have to be stored. With
   ``grad False``, the gradients are approximated with finite differences. If
   you run out of memory, see also :ref:`vlj_batch`.
