"""Module for dense quantum number indexing."""

__authors__ = ('Alexandra M. Imre (@alexmiame)',)
__created__ = '2024-02-17'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import jax
import jax.numpy as jnp
import numpy as np

from viperleed_jax import jax_config  # noqa: F401  # Configure JAX

MAXIMUM_LMAX = 18

# Quantum numbers in the order (0, 0), (1, -1), (1, 0), (1, 1), (2, -2), ...
# There are 2*l + 1 values of m for each l, and (l, m) has the index
# l*(l + 1) + m. This does not depend on the maximum l: a smaller one uses the
# first (l_max + 1)**2 items.
_ALL_L = np.arange(2 * MAXIMUM_LMAX + 1)
_FULL_DENSE_L = np.repeat(_ALL_L, 2 * _ALL_L + 1)
_FULL_DENSE_M = np.arange(_FULL_DENSE_L.size) - _FULL_DENSE_L * (
    _FULL_DENSE_L + 1
)

DENSE_L = {
    l: _FULL_DENSE_L[: (l + 1) ** 2] for l in range(2 * MAXIMUM_LMAX + 1)
}
DENSE_M = {
    l: _FULL_DENSE_M[: (l + 1) ** 2] for l in range(2 * MAXIMUM_LMAX + 1)
}
MINUS_ONE_POW_M = {
    l: jnp.power(-1, DENSE_M[l]) for l in range(2 * MAXIMUM_LMAX + 1)
}


def map_l_array_to_compressed_quantum_index(array, LMAX):
    """Map an array of shape (LMAX+1) to a compressed quantum number index.

    Takes an array of shape (LMAX+1) with values for each L and maps it to a
    dense form of shape (LMAX+1)*(LMAX+1) with the values for each L replicated
    (2L+1) times. I.e. an array
    [val(l=0), val(l=1), val(l=2), ...] is mapped to
    [val(l=0), val(l=1), val(l=1), val(l=1), val(l=2), ...].
    """
    if array.shape[0] != LMAX + 1:
        raise ValueError('Array shape does not match LMAX')
    broadcast_l_index = DENSE_L[LMAX]
    return jnp.asarray(array)[broadcast_l_index]


_vmapped_l_array_to_compressed_quantum_index = jax.vmap(
    jax.vmap(map_l_array_to_compressed_quantum_index, in_axes=(0, None)),
    in_axes=(0, None),
)

vmapped_l_array_to_compressed_quantum_index = jax.jit(
    _vmapped_l_array_to_compressed_quantum_index,
    static_argnums=(1,),
)
