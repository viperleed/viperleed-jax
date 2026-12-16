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
   branch of ViPErLEED (see :ref:`installation`). It uses the *R* factors and
   the new reader for the DISPLACEMENTS file from there.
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
-  The plots of the parameter tree are more compact.
-  The files with the history of the optimization also contain the names of the
   parameters.

Fixed
-----

-  With two algorithms, the second one now starts from the best result of the
   first. Before, SLSQP started from a different structure if CMA-ES was first
   and preconditioning was used.
-  BFGS with gradients now works in ``viperleed.calc``.
-  Parameter values outside of their range are no longer used for the final
   structure. They are set to the limit of the range.
-  Beam intensities were wrong if the electron beam was not at normal incidence.
-  The displacement ranges of symmetry-linked atoms were wrong for directions
   that are not parallel to an axis.
-  Constraints with a linear operation used the wrong order of the *x*, *y*, and
   *z* coordinates.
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

-  More than one line in the DISPLACEMENTS file can set ranges for the same
   atoms.
-  The number of generations for the convergence criterion of CMA-ES can be set
   with ``convergence_gens``. See :ref:`vlj_algo`.

Fixed
-----

-  Displacements along the surface normal in the negative direction gave wrong
   amplitudes.
-  Without a reference calculation in the same run, the experimental and the
   calculated beams did not always match.
