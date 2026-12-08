"""Module numerical_library of viperleed_jax.

Parts of viperleed.calc (e.g., the R factor and the interpolation of
I(V) curves) can run with different numerical libraries, selected via
viperleed.calc.lib.dynamic_numerical_lib. viperleed_jax needs them to
run with JAX (and interpax), e.g., to compute gradients and to compile
them. The replacement is confined to the use_jax context manager, so
that other users of viperleed.calc in the same process are unaffected.
"""

__authors__ = (
    'Alexandra Mia Imre (@alexmiame)',
    'Michele Riva (@michele-riva)',
)
__created__ = '2026-12-08'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

from functools import partial
from functools import wraps

from viperleed.calc.lib import dynamic_numerical_lib as dnl


def jax_replacements():
    """Return the JAX objects that replace NumPy and SciPy ones in dnl.

    Returns
    -------
    replacements : dict
        Keys are names among dynamic_numerical_lib.SWAPPABLE, values
        the corresponding JAX (or interpax) objects.
    """
    # Import JAX only now: importing it is slow
    import interpax  # noqa: PLC0415
    import jax  # noqa: PLC0415

    from viperleed_jax import jax_config  # noqa: F401, PLC0415

    return {
        'CubicSpline': partial(interpax.CubicSpline, check=False),
        'PPoly': interpax.PPoly,
        'bincount': jax.numpy.bincount,
        'segment_sum': jax.ops.segment_sum,
        'stop_gradient': jax.lax.stop_gradient,
        'vmap': jax.vmap,
        'xp': jax.numpy,
    }


def use_jax():
    """Return a context manager in which viperleed.calc uses JAX.

    The NumPy and SciPy objects of dynamic_numerical_lib are replaced
    with JAX ones while in the context, and restored on exit.

    Returns
    -------
    context : contextlib.AbstractContextManager
        The context in which viperleed.calc uses JAX.
    """
    return dnl.use_numerical_library(**jax_replacements())


def with_jax(func):
    """Decorate `func` so that it runs in the use_jax context."""
    @wraps(func)
    def _wrapper(*args, **kwargs):
        with use_jax():
            return func(*args, **kwargs)
    return _wrapper
