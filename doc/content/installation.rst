.. _installation:

============
Installation
============

``viperleed-jax`` is installed with ``pip`` from its
`GitHub repository <https://github.com/viperleed/viperleed-jax>`__. It is not
available on the Python Package Index (PyPI) yet.

Requirements
============

-  Python 3.11 or newer. ``viperleed.calc`` itself also runs on older versions,
   but `JAX <https://docs.jax.dev>`__ does not.

-  `Git <https://git-scm.com>`__, for downloading the code from GitHub.

-  A version of ViPErLEED that supports ``viperleed-jax``, see the warning
   below.

-  The TensErLEED source code and a Fortran compiler for the reference
   calculation. See
   :ref:`Installing tensor-LEED dependencies<viperleed:install_tensor_leed_deps>`
   in the ViPErLEED documentation.

.. warning::
   At the moment, the search with ``viperleed-jax`` does not work with a
   released version of ViPErLEED. It needs the ``viperleed-jax-plugin`` branch
   of the `viperleed repository <https://github.com/viperleed/viperleed>`__
   (`pull request #333 <https://github.com/viperleed/viperleed/pull/333>`__).
   This will change with the first release of ``viperleed-jax`` as a plugin.


Installing for CPU
==================

We recommend using a new
`virtual environment <https://docs.python.org/3/library/venv.html>`__. Activate
it, then install the ViPErLEED branch first:

.. code-block:: console

   python -m pip install "viperleed @ git+https://github.com/viperleed/viperleed.git@viperleed-jax-plugin"

Next, go to a folder where you want to keep the source code of
``viperleed-jax``. Download the code and install it:

.. code-block:: console

   git clone https://github.com/viperleed/viperleed-jax.git
   python -m pip install -e ./viperleed-jax joblib

This also installs all the Python packages that are needed. Do not delete the
``viperleed-jax`` folder: Python loads the code from there. Check the
installation with

.. code-block:: console

   python -c "import viperleed_jax"

This should finish without an error.

.. note::
   The order is important. If ViPErLEED is not installed yet, installing
   ``viperleed-jax`` also installs the latest released version of ViPErLEED,
   which does not work with it. If this happened, run

   .. code-block:: console

      python -m pip install --force-reinstall --no-deps "viperleed @ git+https://github.com/viperleed/viperleed.git@viperleed-jax-plugin"

.. note::
   The option ``-e`` is needed. At the moment, parts of ``viperleed-jax`` are
   missing if you install it without ``-e``, or directly from the address of the
   repository. The search also needs the ``joblib`` package, which is not
   installed automatically yet.


.. _gpu_support:

GPU support
===========

By default, JAX runs on the CPU. To use a GPU, you need the version of the
``jaxlib`` package that fits your hardware. For NVIDIA GPUs with CUDA 12, use
the ``cuda12`` extra when you install ``viperleed-jax``:

.. code-block:: console

   python -m pip install -e "./viperleed-jax[cuda12]" joblib

For all other cases, install ``viperleed-jax`` as for the CPU, then follow the
`JAX installation instructions <https://docs.jax.dev/en/latest/installation.html>`__.
Make sure to select the correct architecture (e.g., NVIDIA or AMD) and CUDA
version (e.g., 12 or 13). The JAX instructions also list the drivers that you
need and the operating systems that are supported.

To check which devices JAX can use, run

.. code-block:: console

   python -c "import jax; print(jax.devices())"

``viperleed.calc`` also writes the number of GPUs to its log file when the
search starts, or a warning if JAX does not find any.
