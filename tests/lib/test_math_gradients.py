"""Tests for gradients of functions in module math of viperleed_jax.lib."""

import jax
import pytest
from jax import numpy as jnp

from viperleed_jax.lib.math import safe_hypot, spherical_harmonics_components

_L_MAX = 2


@pytest.mark.parametrize(
    'vector',
    [
        pytest.param((0.1, 0.0, 0.0), id='up'),
        pytest.param((-0.1, 0.0, 0.0), id='down'),
        pytest.param((0.0, 0.0, 0.0), id='zero'),
    ],
)
def test_spherical_harmonics_gradient_on_z_axis(vector):
    """Check for finite gradients without in-plane displacement."""

    def real_and_imag(zxy):
        components = spherical_harmonics_components(_L_MAX, zxy)
        return jnp.concatenate([components.real, components.imag])

    jacobian = jax.jacrev(real_and_imag)(jnp.array(vector))
    assert jnp.isfinite(jacobian).all()


@pytest.mark.parametrize(
    'x, y, value, gradient',
    [
        (3.0, -4.0, 5.0, (0.6, -0.8)),
        (0.0, -2.0, 2.0, (0.0, -1.0)),
        (2.0, 0.0, 2.0, (1.0, 0.0)),
        (0.0, 0.0, 0.0, (0.0, 0.0)),
    ],
)
def test_safe_hypot(x, y, value, gradient):
    """Check value and derivatives against literal values."""
    result, result_gradient = jax.value_and_grad(safe_hypot, (0, 1))(x, y)
    assert result == pytest.approx(value)
    assert result_gradient == pytest.approx(gradient)
