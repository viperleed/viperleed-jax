.. _vlj_batch:

VLJ_BATCH
=========

VLJ_BATCH sets how many energies and how many atoms ``viperleed-jax`` processes
at the same time (i.e., the batch sizes) during the
:ref:`tensor-LEED<viperleed:tensor_leed>` optimization. Larger batches are
generally faster, but need more memory.

**Default**: VLJ_BATCH = atoms -1, energies -1 (i.e., all atoms and all
energies at once)

**Syntax**:

::

   VLJ_BATCH = atoms 20, energies 80 ! batches of 20 atoms and 80 energies
   VLJ_BATCH = energies 20           ! batches of 20 energies and all atoms

**Acceptable values**: One or both of ``atoms`` and ``energies``, each followed
by a positive integer or by ``-1``, separated by a comma. ``-1`` means all atoms
or all energies. Alternative names: ``atom`` and ``a`` for ``atoms``;
``energy`` and ``e`` for ``energies``.

The two batch sizes are independent of each other. One that you do not give
keeps its default.

You can give VLJ_BATCH on several lines. All lines are used. If a setting is
given more than once, the last value counts.

If you run out of memory:

#. Reduce the batch size for the energies.
#. If this is not enough, also reduce the batch size for the atoms. In most
   calculations, atoms are the "inner" loop, so it is better to keep their batch
   size large.
#. If this is still not enough, and you use SLSQP or BFGS, set ``grad False``
   for this algorithm, see :ref:`VLJ_ALGO<vlj_algo_grad>`. This can save much
   more memory than smaller batches.

.. tip::

   Choose batch sizes that divide the total number without remainder. For
   example, for 208 energy steps, you could use energy batch sizes of 26, 52,
   104, or 208. The number of energy steps is set by
   :ref:`THEO_ENERGIES<viperleed:theo_energies>`.

   If a site can be occupied by more than one element (see
   :ref:`VIBROCC<viperleed:vibrocc>`), each element counts as a separate atom
   for the batch size.
