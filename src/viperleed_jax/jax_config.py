"""Module jax_config of viperleed_jax.

Importing this module configures JAX as viperleed_jax needs it (e.g.,
with 64-bit precision enabled). Every module of viperleed_jax that
uses JAX imports this module right after JAX, so that the
configuration is in place before any array is created. Importing the
viperleed_jax package itself does not import JAX: the modules that
viperleed loads to discover the plugin must be cheap to import.
"""

__authors__ = (
    'Alexandra Mia Imre (@alexmiame)',
    'Michele Riva (@michele-riva)',
)
__created__ = '2026-12-08'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

from jax import config

config.update('jax_debug_nans', False)
config.update('jax_enable_x64', True)
config.update('jax_disable_jit', False)
config.update('jax_log_compiles', False)
