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
   Later versions will work with a released version of ViPErLEED.


Installing for CPU
==================

We recommend using a new
`virtual environment <https://docs.python.org/3/library/venv.html>`__. Activate
it, then install the ViPErLEED branch first:

.. code-block:: console

   python -m pip install "viperleed @ git+https://github.com/viperleed/viperleed.git@viperleed-jax-plugin"

Then install ``viperleed-jax``:

.. code-block:: console

   python -m pip install "viperleed-jax @ git+https://github.com/viperleed/viperleed-jax.git"

This also installs all the Python packages that are needed. Check the
installation by loading the parts that the search uses:

.. code-block:: console

   python -c "import viperleed_jax.from_objects, viperleed_jax.optimization.iterator"

This should finish without an error. If your computer has an NVIDIA GPU, JAX may
show a message that it uses the CPU instead. See :ref:`gpu_support`.

.. note::
   The order is important. If ViPErLEED is not installed yet, installing
   ``viperleed-jax`` also installs the latest released version of ViPErLEED,
   which does not work with it. If this happened, run

   .. code-block:: console

      python -m pip install --force-reinstall --no-deps "viperleed @ git+https://github.com/viperleed/viperleed.git@viperleed-jax-plugin"


.. _gpu_support:

GPU support
===========

By default, JAX runs on the CPU. To use a GPU, you need the version of the
``jaxlib`` package that fits your hardware. For NVIDIA GPUs with CUDA 12, use
the ``cuda12`` extra when you install ``viperleed-jax``:

.. code-block:: console

   python -m pip install "viperleed-jax[cuda12] @ git+https://github.com/viperleed/viperleed-jax.git"

For all other cases, install ``viperleed-jax`` as for the CPU, then follow the
`JAX installation instructions <https://docs.jax.dev/en/latest/installation.html>`__.
Make sure to select the correct architecture (e.g., NVIDIA or AMD) and CUDA
version (e.g., 12 or 13). The JAX instructions also list the drivers that you
need and the operating systems that are supported.

To check which devices JAX can use, run

.. code-block:: console

   python -c "import jax; print(jax.devices())"

If JAX does not find a GPU, a warning is also shown in the terminal when the
search starts. This warning is not written to the log file.
