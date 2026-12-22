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
   VLJ_ALGO = CMAES, LBFGSB  ! use CMA-ES first, then L-BFGS-B
   VLJ_ALGO = SLSQP          ! use only the SLSQP algorithm

   ! Change the settings of an algorithm
   VLJ_ALGO CMAES = ftol 1e-4, gens 100, pop 50
   VLJ_ALGO SLSQP = grad False

**Acceptable values**: Without a flag, one or two of ``BFGS``, ``CMAES``,
``LBFGSB``, and ``SLSQP``, separated by commas. With the name of an algorithm
as the flag, one or more pairs of a setting and its value, separated by commas.
The settings of each algorithm are listed below. Upper and lower case are
equivalent.

You can give VLJ_ALGO on several lines, with and without flags. All lines are
used. If the algorithms or a setting of an algorithm are given more than once,
the last value counts.

If you give two algorithms, the optimization has two steps. The second
algorithm starts from the best result of the first one. This way, you can
combine the global search of CMA-ES with the local refinement of a
gradient-based algorithm such as SLSQP or L-BFGS-B. See also the
``precondition`` setting of :ref:`vlj_config`, which controls whether the second
step also uses what CMA-ES has learned about the shape of the *R*-factor
surface.

CMA-ES is deterministic. A CMA-ES step that follows a step that did not improve
on the start therefore starts from the same point and repeats that run, e.g.,
with ``VLJ_ALGO = CMAES, CMAES``.

Each step starts from the best structure found so far. Before the first step,
``viperleed-jax`` calculates the *R* factor of the starting structure (the
reference structure plus any offsets, with the inner potential from its
pre-optimization). The result of the search is the best structure of all steps.
If no step finds a better one than the start, the start is the result. The log
file then contains a warning, and the result is listed as an additional step
named ``start``. The warning names the
``POSCAR_TLOpt_<i>_<algorithm>_intermediate`` and
``VIBROCC_TLOpt_<i>_<algorithm>_intermediate`` files, which contain the best
structure that each algorithm found on its own, even if it is worse than the
start.

For the ``start`` step, ``POSCAR_TLOpt_<i>_start_intermediate``,
``VIBROCC_TLOpt_<i>_start_intermediate``, and ``TLOpt_<i>_start_history.npz``
are also written. The plots of the trajectory and of the progress of the *R*
factor show the ``start`` step as a segment with one point.

A step whose best *R* factor only equals that of the start (a tie) does not
count as an improvement. The start is then the result of that step. Its history
still contains everything that the step evaluated.


.. _vlj_algo_bfgs:

BFGS
----

BFGS (Broyden–Fletcher–Goldfarb–Shanno) is a local, gradient-based optimization
algorithm. It is well suited for problems with many parameters.
:ref:`SLSQP<vlj_algo_slsqp>` calculates the gradient once per iteration. BFGS
also calculates it at each point that it tries on the way. ``viperleed-jax``
uses the implementation in
`SciPy <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-bfgs.html>`__.

BFGS stops when the *R* factor changes by less than 10\ :sup:`−6` in one
iteration, with either value of ``grad``.

BFGS does not know about the limits of the parameter ranges and may leave
them. In this case, the log file contains a warning that names the parameters
and the limits. The parameters are set to the closest limit, and the *R* factor
is calculated again for the structure at the limits. The *R* factor of the
result therefore belongs to the structure that is written. If BFGS ends far
outside the limits, this *R* factor can be much worse than the one that BFGS
reached. Prefer :ref:`L-BFGS-B<vlj_algo_lbfgsb>` or
:ref:`SLSQP<vlj_algo_slsqp>`, which respect the limits.

**Default**: VLJ_ALGO BFGS = grad True

The available settings are:

-  ``grad``: Whether gradients are calculated with automatic differentiation.
   ``True`` or ``False``. See the :ref:`note below<vlj_algo_grad>`.
   Alternative name: ``use_grad``.

-  ``grad_damping``: Deprecated, has no effect, as for
   :ref:`SLSQP<vlj_algo_slsqp>`.


CMAES
-----

CMA-ES (Covariance Matrix Adaptation Evolution Strategy) is a global
optimization algorithm. It is well suited for noisy problems with many
parameters. ``viperleed-jax`` uses the implementation in the
Clinamen2 library :cite:p:`Clinamen2`.

**Default**: VLJ_ALGO CMAES = convergence_gens 5, ftol 1e-3, gens 200,
pop 30

**Syntax**:

::

   VLJ_ALGO CMAES = ftol 1e-4, gens 100, pop 50
   VLJ_ALGO CMAES = convergence_gens 10, ftol 1e-5, gens 400

The available settings are:

-  ``convergence_gens``: The number of generations that are considered for the
   ``ftol`` criterion. An integer, 2 or larger. With 1, CMA-ES always stops
   after the first generation.
   The result of CMA-ES is the best structure of all generations, also if it
   was found before the last ``convergence_gens`` generations.
   Alternative names: ``lookback``, ``lookback_gens``.

-  ``ftol``: Convergence criterion on the *R* factor. The algorithm stops when
   the standard deviation of the best *R* factors of the last
   ``convergence_gens`` generations is below this value. A positive number.
   Alternative names: ``tol``, ``tolerance``.

-  ``gens``: Maximum number of generations. The algorithm stops earlier if it
   converges. A positive integer.
   Alternative names: ``max_gens``, ``generations``.

-  ``pop``: Population size, i.e., the number of samples per generation.
   A positive integer.
   Alternative names: ``population``, ``pop_size``.


.. _vlj_algo_lbfgsb:

LBFGSB
------

L-BFGS-B (limited-memory BFGS with bounds) is a local, gradient-based
optimization algorithm like :ref:`BFGS<vlj_algo_bfgs>`, but it respects the
limits of the parameter ranges. It is the recommended alternative to BFGS. In a
test on Ag(100) after CMA-ES, it reached the same *R* factor as SLSQP (within
10\ :sup:`−6`) with 11 to 14 *R*-factor evaluations. BFGS needed about three
times as many, and ended outside of the limits. ``viperleed-jax`` uses the
implementation in
`SciPy <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html>`__.
L-BFGS-B stops when the *R* factor decreases by less than 10\ :sup:`−8`
relative to its value in one iteration.

**Default**: VLJ_ALGO LBFGSB = grad True

The available setting is:

-  ``grad``: Whether gradients are calculated with automatic differentiation.
   ``True`` or ``False``. See the :ref:`note below<vlj_algo_grad>`. With
   ``False``, the gradients are approximated with finite differences, which
   needs about six times as many *R*-factor evaluations.
   Alternative name: ``use_grad``.


.. _vlj_algo_slsqp:

SLSQP
-----

SLSQP (Sequential Least Squares Programming) is another local, gradient-based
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


.. _vlj_algo_grad:

.. note::
   The ``grad`` setting of SLSQP, BFGS, and L-BFGS-B can change the speed of the
   optimization a lot. With ``grad True``, the gradients are calculated with
   automatic differentiation. This can be more efficient, but it may need much
   more memory, as intermediate results have to be stored. With
   ``grad False``, the gradients are approximated with finite differences.

   If you run out of memory, first reduce the batch sizes with
   :ref:`vlj_batch`: the one for the energies first, then the one for the atoms.
   If this is not enough, set ``grad False``, which can save much more memory.
