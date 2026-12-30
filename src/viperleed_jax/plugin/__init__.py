"""Package plugin of viperleed_jax.

The glue that makes viperleed_jax a plugin of viperleed.calc. Its
modules are registered as entry points in group 'viperleed.plugins'
(see pyproject.toml), and viperleed imports them every time it looks
for plugins: importing them must be cheap. JAX is imported only when
the backend actually runs.

Its modules are:
- backend: JaxSearch, the search backend (BACKEND search = viperleed-jax).
- parameters: JaxParameters, i.e., VLJ_ALGO, VLJ_BATCH, and VLJ_CONFIG.
- search: the structure search run by JaxSearch.
"""

__authors__ = ('Michele Riva (@michele-riva)',)
__created__ = '2026-12-08'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'
