.. _changelog:

=========
Changelog
=========

This page lists the changes that are relevant for users of ``viperleed-jax``.


Changes after version 0.10.0
============================

These changes are part of the current code on GitHub, but not of a tagged
version yet. The version number is still 0.10.0.

Changed
-------

-  ``viperleed-jax`` needs the current state of the ``viperleed-jax-plugin``
   branch of ViPErLEED (see :ref:`installation`).
-  ``viperleed-jax`` needs newer versions of other packages: JAX 0.8.3,
   interpax 0.3.13, equinox 0.13, and NumPy 2.0, or later.
-  SLSQP stops when the *R* factor changes by less than 10\ :sup:`−8` in one
   iteration. It could stop much too early before. It now takes more steps, but
   gets closer to the minimum. See :ref:`vlj_algo`.
-  The ``grad_damping`` setting of :ref:`vlj_algo` is deprecated and has no
   effect.
-  The default for ``t-leed-l_max`` in :ref:`vlj_config` is the highest value
   that the reference calculation has used. In version 0.10.0, it was the upper
   limit of LMAX.

   The code on GitHub from December 2025 to December 2026 used one less than the
   upper limit of LMAX. With this code, the amplitudes were less accurate if
   LMAX was constant, or if the reference calculation reached the upper limit.
   Tagged versions are not affected.
-  A target with atom numbers and layers in the DISPLACEMENTS file, e.g.,
   ``Ag 1 L(2)``, selects all atoms with one of the numbers or in one of the
   layers. Before, it selected only atoms that fulfill both conditions.
-  Single values instead of ranges in the DISPLACEMENTS file are not supported
   yet. They now cause a clear error. Some of them were ignored before.
-  Constraints that have no effect because the atoms are already linked cause a
   warning instead of an error.
-  The result of CMA-ES is the best structure of all generations. Before, it was
   the best one of the last ``convergence_gens`` generations only. The next
   step starts from it. See :ref:`vlj_algo`.
-  Each step of a search with two algorithms starts from the best structure so
   far, including the starting structure, for which the *R* factor is now
   calculated. If no step finds a better structure, the starting structure is
   kept, and a warning names the ``*_intermediate`` files that contain the
   results of each algorithm. See :ref:`vlj_algo`.
-  The warnings about parameters close to the limits of their range and about
   values outside of them name the parameters and the limit (#27).
-  The warning about parameters close to the limits after CMA-ES is written by
   the iterator of the optimization. Code that uses ``CMAESOptimizer`` directly
   no longer gets it.
-  The ``use_symmetry`` setting of :ref:`vlj_config` is no longer marked as
   experimental: tests show that the amplitudes, the *R* factor and its gradient
   agree with and without it, also for 3-fold symmetry (#43).
-  The progress of CMA-ES is written to the log file.
-  The plots that show how the parameters depend on each other
   (``parameter_space_*.pdf``) are more compact.
-  The files with the history of the optimization (``TLOpt_*_history.npz``) also
   contain the names of the parameters. The name gives the direction in which an
   atom moves if the parameter increases: ``z`` is away from the bulk, ``-z`` is
   into the bulk. Parameters for ranges along *z* can have the opposite direction
   compared to files from earlier versions.

Added
-----

-  The L-BFGS-B algorithm can be selected with ``VLJ_ALGO = LBFGSB``, with the
   ``grad`` setting. Unlike BFGS, it respects the limits of the parameter
   ranges. It is recommended instead of BFGS (#40). See :ref:`vlj_algo`.
-  Directions in the DISPLACEMENTS file can be given relative to the unit-cell
   vectors, e.g., ``a``, ``b``, or ``ab[1 2]``, for ranges and offsets of atom
   positions. ``[1 2]`` is equivalent to ``ab[1 2]``.

Fixed
-----

The first four bugs in this list gave wrong results without an error message.
They are also in the code on GitHub before 17 December 2026, in addition to the
versions given for each of them.

.. note::
   If a new run starts from the tensor files of an earlier run, e.g., with
   ``RUN = 3``, and the structure was changed in between, e.g., by the search of
   that run, run a new reference calculation first. Otherwise the search starts
   from the structure of the reference calculation and gives wrong results
   without an error message: for changed positions with any setting, and for
   changed vibration amplitudes or occupations with ``recalc_ref_t_matrices
   True``. This is not fixed yet. Several search blocks in one run are not
   affected.

-  Positive *z* values in the DISPLACEMENTS file move atoms away from the bulk.
   Before, they moved atoms into the bulk, e.g., ``z = 0 0.2`` was searched from
   0 to −0.2 Å. All versions up to 0.10.0 are affected, for:

   -  Ranges that are not symmetric around zero, along *z* or any direction with
      a *z* component, e.g., ``xyz`` or ``xyz[1 0 1]``.
   -  Offsets along such directions.
   -  Constraints with a matrix that mixes *z* with *x* or *y*.

-  If an atom has both an offset and a range, the range is centered on the
   offset. Before, it was in the wrong place, e.g., with an offset of 0.07 Å
   along *x*, a range of ±0.05 Å was searched from −0.19 to −0.07 Å instead of
   0.02 to 0.12 Å. Versions 0.7.0 to 0.10.0 are affected, for atom positions,
   vibration amplitudes, and occupations.
-  The onset height of the inner potential follows the outermost atom. Before, it
   followed the deepest one, so it normally did not change. All versions up to
   0.10.0 are affected if the outermost atoms move along *z*. The error of the
   intensities was about 1 % for a movement of 0.02 Å, and 3 % for 0.06 Å, in a
   test on Ag(100). The effect on the *R* factor was small.
-  With ``use_symmetry True`` (the default in :ref:`vlj_config`), the
   amplitudes of atoms that are related to another atom by a rotation other than
   180° or by a mirror that is not along *x* or *y*, and of displaced atoms on
   mirror lines, are right (#43). Before, they were wrong without an error
   message, e.g., on slabs with p3 or p3m1 symmetry. All versions up to 0.10.0
   are affected. ``use_symmetry False`` is not affected.
-  With ``use_symmetry True``, atoms that a ``CONSTRAIN`` line of
   DISPLACEMENTS links by a matrix that involves *z* or shears the
   displacements get the right amplitudes. Before, they were wrong without an
   error message. Matrices that scale the displacements no longer cause an
   error.
-  The ``recalc_ref_t_matrices True`` setting of :ref:`vlj_config` works for
   sites with more than one element or with vacancies. Before, the results were
   meaningless. Versions 0.8.0 to 0.10.0 are affected, and 0.7.0 and 0.7.1 with
   the ``SEARCH_RECALC_TMATRICES`` parameter. The default, ``False``, is not
   affected.
-  ``viperleed-jax`` can be installed directly from the address of its GitHub
   repository (see :ref:`installation`). Before, parts of it were missing unless
   it was installed with the ``-e`` option of ``pip``, and some of the packages
   that it needs were not installed.
-  The search works with JAX 0.12. Before, it stopped with an error.
-  More than one search in the same run works, e.g., with several search blocks
   in the DISPLACEMENTS file, and each block starts from the result of the
   previous one if there is no reference calculation in between. Before, the
   second search stopped with an error in all versions from 0.8.0 to 0.10.0. In
   the code on GitHub from 11 March 2026 on, it did not stop: a block was
   calculated from the reference structure, but its result was added to that of
   the previous block, so the *R* factor and the written structure did not belong
   together. There was no error message. No released version is affected by this.
-  Search blocks with only ``VIB_DELTA`` or ``OCC_DELTA``, or with a range for
   all vibration amplitudes, no longer stop with an error. The first of these
   failed from version 0.7.0 on.
-  Offsets of vibration amplitudes for atoms without a range are used in the
   calculation. Before, they were only written to the VIBROCC file, without an
   error message, in all versions up to 0.10.0.
-  Search offsets in the VIBROCC input file are used as the start of the
   search. Before, they were ignored, without an error message, in all versions
   up to 0.10.0. The result of a search with a single block can therefore change
   if VIBROCC contains search offsets.
-  Differences between the elements or atoms at one site are written to the
   VIBROCC file as search offsets. Before, they were lost, without an error
   message, in all versions up to 0.10.0.
-  The direction of in-plane displacements is calculated more accurately. Before,
   it could be wrong by a small angle if one in-plane component was tiny but not
   zero, e.g., rounding errors of about 1e-16 Å left by a previous search block.
   The *R* factor at the start of the next block then differed by about 1e-5.
   There was no error message. All versions up to 0.10.0 are affected, but
   normally by less than that, as in-plane displacements change by about 1e-8
   relative.
-  With two algorithms, the second one now starts from the best result of the
   first. Before, SLSQP could start from a different structure if CMA-ES was
   first and the ``precondition`` setting of :ref:`vlj_config` was on.
-  BFGS with gradients can be used in a search. Before, it stopped with an
   error.
-  Parameter values outside of their range (possible with BFGS) are no longer
   used for the final structure. They are set to the limit of the range, and the
   *R* factor is calculated again for the structure at the limits. Before, the
   reported *R* factor belonged to the values outside of the range.
-  Beam intensities were wrong if the electron beam was not at normal incidence.
-  The ranges for atom positions in the DISPLACEMENTS file could be wrong, also
   for atoms that are not linked to others. Three kinds of ranges were affected:

   -  Ranges that do not include zero. They could be extended to zero, e.g., an
      *x* range from 0.05 to 0.15 became 0 to 0.15.
   -  Ranges along a direction that is not parallel to the *x*, *y*, or *z* axis,
      also if this is only the case for one of several linked atoms.
   -  Ranges that are not symmetric around zero, if linked atoms move in
      opposite directions, e.g., because of a mirror plane.

-  Constraints that use a matrix to relate the displacements of atoms used the
   wrong order of the *x*, *y*, and *z* coordinates.
-  Symmetry was not applied correctly to atoms that can only move along one
   direction in the surface plane.
-  Atom numbers that are larger than the number of non-bulk atoms no longer
   cause an error.
-  Tensor files that were written on Windows can be read.


Version 0.10.0 (2025-12-05)
===========================

Changed
-------

-  The occupations of the elements on one site are limited to a total of 1 with
   a new method. The ``occ_norm`` setting of :ref:`vlj_config` no longer has an
   effect.
-  The *R* factors and the interpolation of the *I*\ (*V*) curves are those of
   ViPErLEED.

Added
-----

-  More than one line in the DISPLACEMENTS file can set ranges for the positions
   of the same atoms, if the directions are perpendicular to each other.
-  The number of generations for the convergence criterion of CMA-ES can be set
   with ``convergence_gens``. See :ref:`vlj_algo`.

Fixed
-----

-  Displacements along the surface normal away from the bulk gave wrong
   amplitudes.
-  Without a reference calculation in the same run, the experimental and the
   calculated beams did not always match.
