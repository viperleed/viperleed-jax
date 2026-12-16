.. _index:

===========================
viperleed-jax documentation
===========================

``viperleed-jax`` is a plugin for the ``viperleed.calc`` Python package of
`ViPErLEED <https://www.viperleed.org>`__, an open-source package for
quantitative low-energy electron diffraction [LEED-\ *I*\ (*V*)].
``viperleed-jax`` computes tensor-LEED intensities on the fly with
`JAX <https://docs.jax.dev>`__. This allows gradient-based structure
optimization and GPU acceleration.

The source code of ``viperleed-jax`` is hosted on GitHub at
`<https://github.com/viperleed/viperleed-jax>`__. Information on all other
parts of the ViPErLEED project, including ``viperleed.calc``, can be found
in the :doc:`ViPErLEED documentation<viperleed:index>`.

.. note::
   Some parts of this documentation are still missing: how to select
   ``viperleed-jax`` for a search in ``viperleed.calc``, which features it
   supports, and how to use it from Python (API).

.. Add new pages to the toctree with the fitting caption below, by
   path relative to this folder and without extension (e.g., a new
   file content/installation.rst becomes content/installation). Add
   a new toctree with its own :caption: for a new group of pages.
   An empty toctree adds nothing to the sidebar.

.. toctree::
   :caption: User guide
   :maxdepth: 2

   content/installation
   content/parameters/vlj_algo
   content/parameters/vlj_batch
   content/parameters/vlj_config

.. toctree::
   :caption: API
   :maxdepth: 2

.. toctree::
   :caption: About
   :maxdepth: 2

   content/citing
   content/changelog
