"""ViPErLEED JAX Plugin.

Importing this package does not import JAX: viperleed imports parts of
it (see viperleed_jax.plugin) every time it looks for its plugins. The
classes below are imported only when first accessed.
"""

from importlib import import_module

_LAZY_ATTRIBUTES = {
    'AtomBasis': 'viperleed_jax.atom_basis',
    'ParameterSpace': 'viperleed_jax.parameter_space',
    'TensorLEEDCalculator': 'viperleed_jax.tensor_calculator',
}

__all__ = tuple(_LAZY_ATTRIBUTES)


def __getattr__(name):
    """Import the public classes of this package only when needed."""
    try:
        module_name = _LAZY_ATTRIBUTES[name]
    except KeyError:
        msg = f'module {__name__!r} has no attribute {name!r}'
        raise AttributeError(msg) from None
    return getattr(import_module(module_name), name)


def __dir__():
    """Return the names of this package, including the lazy ones."""
    return sorted((*globals(), *_LAZY_ATTRIBUTES))
