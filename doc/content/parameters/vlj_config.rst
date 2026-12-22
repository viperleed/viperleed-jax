.. _vlj_config:

VLJ_CONFIG
==========

VLJ_CONFIG sets general options of ``viperleed-jax`` for the
:ref:`tensor-LEED<viperleed:tensor_leed>` optimization. They control how
amplitude changes are calculated and how the optimization is done. The methods
are described in :cite:t:`imreStructuralOptimizationTensorLEED2026`.

**Default**: VLJ_CONFIG = precondition True, preoptimize_v0r True,
recalc_ref_t_matrices False, use_symmetry True. See below for ``t-leed-l_max``.

**Syntax**:

::

   VLJ_CONFIG = precondition False          ! do not use preconditioning
   VLJ_CONFIG = precondition False, t-leed-l_max 8
   VLJ_CONFIG = recalc_ref_t_matrices True  ! use recalculated t-matrices

**Acceptable values**: One or more pairs of a setting and its value, separated
by commas. The settings are listed below.

You can give VLJ_CONFIG on several lines. All lines are used. If a setting is
given more than once, the last value counts.

The available settings are:

-  ``occ_norm``: Has no effect. It used to select how the occupations of the
   elements on one site are limited to a total of 1. The values ``mirror`` and
   ``project`` are still accepted.
   Alternative names: ``occ``, ``occupation``.

   .. versionchanged:: 0.10.0
      The setting is ignored. ``viperleed-jax`` converts the occupations such
      that their total never exceeds 1.

-  ``precondition``: Whether the second step of a two-step optimization uses
   the result of CMA-ES to scale the parameters. ``True`` or ``False``.
   This only has an effect if CMA-ES is the first algorithm, e.g., CMA-ES
   followed by SLSQP. See :ref:`vlj_algo`.

   The parameters are scaled with their standard deviations in the covariance
   matrix of CMA-ES. The idea is that this matrix becomes proportional to the
   inverse of the Hessian matrix of the *R* factor
   :cite:p:`shirCovarianceHessianRelationEvolution2020`. It thus contains
   information on how strongly the *R* factor depends on each parameter.
   Preconditioning can improve the convergence of the second step.

   **Default**: ``True``. Alternative name: ``precon``.

-  ``preoptimize_v0r``: Whether the shift of the real part of the inner
   potential, :math:`V_{0\mathrm{r}}`, is optimized on its own before the main
   optimization. If ``True``, the *R* factor is calculated for each shift in
   :ref:`IV_SHIFT_RANGE<viperleed:ivshiftrange>`. The optimization starts from
   the best one.

   The *R* factor is very sensitive to :math:`V_{0\mathrm{r}}`. This setting
   can thus help to find a better starting point.

   If ``False``, the optimization starts from the best shift of the previous
   search in the same run or, for the first search, of the *R*-factor
   calculation that follows the reference calculation. If the run contained
   neither, the optimization starts without a shift. The *R* factor of the
   starting structure may then be much too high.

   **Default**: ``True``. Alternative name: ``preopt``.

-  ``recalc_ref_t_matrices``: Whether the t-matrices of the reference structure
   are calculated again. ``True`` or ``False``. If ``False``, they are read
   from the tensor files, i.e., they are those of the
   :ref:`reference calculation<viperleed:ref-calc>`.

   ``viperleed-jax`` does not calculate t-matrices in the same way as the
   TensErLEED reference calculation. The results for the reference structure are
   thus slightly different. Amplitude changes are calculated from the
   differences between the t-matrices of the perturbed structure and those of
   the reference structure. This setting can therefore slightly change the
   amplitudes and the *R* factor.

   ``True`` gives wrong results if a new run starts from existing tensor files,
   and the occupations or vibration amplitudes were changed after the reference
   calculation, e.g., by a search in an earlier run. Run a new reference
   calculation in this case. Several search blocks in one run are not affected.

   **Default**: ``False``. Alternative name: ``recalc``.

-  ``t-leed-l_max``: Largest angular momentum quantum number :math:`\ell` that
   is used in the tensor-LEED calculation. A positive integer that is not
   larger than the maximum value used in the reference calculation.

   **Default**: The highest value that the reference calculation has used. This
   can be smaller than the upper limit of :ref:`LMAX<viperleed:lmax>`: unless
   LMAX is constant, the reference calculation selects the value for each energy
   with :ref:`PHASESHIFT_EPS<viperleed:phaseshiftmin>`.

   Alternative names: ``t_leed_lmax``, ``l_max``, ``lmax``.

-  ``use_symmetry`` (experimental): Whether the calculation of the propagators
   makes use of the symmetry of the slab. ``True`` or ``False``. This can make
   the calculation much faster.

   Experimental for slabs with rotations other than 180° or with mirrors that
   are not along *x*, e.g., p3m1 or p4m: for atoms that are related by such an
   operation, the propagators, and thus the results, can be wrong. Use
   ``use_symmetry False`` for these slabs. A test shows that the amplitudes
   agree with and without ``use_symmetry`` for 180° rotations and mirrors
   along *x*.

   **Default**: ``True``. Alternative name: ``symmetry``.
