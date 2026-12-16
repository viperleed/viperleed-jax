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
-  The default for ``t-leed-l_max`` in :ref:`vlj_config` is one less than the
   upper limit of LMAX. It was equal to the upper limit before.
-  A target with atom numbers and layers in the DISPLACEMENTS file, e.g.,
   ``Ag 1 L(2)``, selects all atoms with one of the numbers or in one of the
   layers. Before, it selected only atoms that fulfill both conditions.
-  Single values instead of ranges in the DISPLACEMENTS file are not supported
   yet. They now cause a clear error. Some of them were ignored before.
-  Constraints that have no effect because the atoms are already linked cause a
   warning instead of an error.
-  The progress of CMA-ES is written to the log file.
-  The plots that show how the parameters depend on each other
   (``parameter_space_*.pdf``) are more compact.
-  The files with the history of the optimization (``TLOpt_*_history.npz``) also
   contain the names of the parameters.

Added
-----

-  Directions in the DISPLACEMENTS file can be given relative to the unit-cell
   vectors, e.g., ``a``, ``b``, or ``ab[1 2]``, for ranges and offsets of atom
   positions.

Fixed
-----

-  ``viperleed-jax`` can be installed directly from the address of its GitHub
   repository (see :ref:`installation`). Before, parts of it were missing unless
   it was installed with the ``-e`` option of ``pip``, and some of the packages
   that it needs were not installed.
-  The search works with JAX 0.12. Before, it stopped with an error.
-  More than one search in the same run works, e.g., with several search blocks
   in the DISPLACEMENTS file. Before, the second search stopped with an error.
-  With two algorithms, the second one now starts from the best result of the
   first. Before, SLSQP could start from a different structure if CMA-ES was
   first and the ``precondition`` setting of :ref:`vlj_config` was on.
-  BFGS with gradients now works in ``viperleed.calc``.
-  Parameter values outside of their range are no longer used for the final
   structure. They are set to the limit of the range.
-  Beam intensities were wrong if the electron beam was not at normal incidence.
-  The ranges for atom positions in the DISPLACEMENTS file could be wrong, also
   for atoms that are not linked to others. Three kinds of ranges were affected:

   -  Ranges that do not include zero. They could be extended to zero, e.g., a
      *z* range from 0.05 to 0.15 became 0 to 0.15.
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

-  Displacements along the surface normal in the negative direction gave wrong
   amplitudes.
-  Without a reference calculation in the same run, the experimental and the
   calculated beams did not always match.
