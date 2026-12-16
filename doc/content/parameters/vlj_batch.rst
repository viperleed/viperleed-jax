.. _vlj_batch:

VLJ_BATCH
=========

VLJ_BATCH sets how many energies and how many atoms ``viperleed-jax`` processes
at the same time (i.e., the batch sizes) during the
:ref:`tensor-LEED<viperleed:tensor_leed>` optimization. Larger batches are
generally faster, but need more memory.

**Default**: VLJ_BATCH = energies -1, atoms -1 (i.e., all energies and all
atoms at once)

**Syntax**:

::

   VLJ_BATCH = energies 80, atoms 20 ! batches of 80 energies and 20 atoms
   VLJ_BATCH = energies 20           ! batches of 20 energies and all atoms

**Acceptable values**: One or both of ``energies`` and ``atoms``, each followed
by a positive integer or by ``-1``, separated by a comma. ``-1`` means all
energies or all atoms. Alternative names: ``energy`` and ``e`` for
``energies``; ``atom`` and ``a`` for ``atoms``.

The two batch sizes are independent of each other. One that you do not give
keeps its default.

Calculations are more efficient when they run on larger arrays. However, more
data has to be kept in memory at once. If you run out of memory, try to reduce
the batch sizes.

.. tip::

   In most calculations, atoms are the "inner" loop. This means that it is
   better to keep a large batch size for the atoms. If you need to reduce the
   memory usage, reduce the batch size for the energies first.

   Choose batch sizes that divide the total number without remainder. For
   example, for 208 energy steps, you could use energy batch sizes of 26, 52,
   104, or 208. The number of energy steps is set by
   :ref:`THEO_ENERGIES<viperleed:theo_energies>`.

   If a site can be occupied by more than one element (see
   :ref:`VIBROCC<viperleed:vibrocc>`), each element counts as a separate atom
   for the batch size.
