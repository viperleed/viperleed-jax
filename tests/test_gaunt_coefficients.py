"""Tests for the stored Gaunt coefficients and their lookup."""

__authors__ = ('Alexandra Mia Imre (@alexmiame)',)
__created__ = '2026-12-27'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import jax
import numpy as np
import pytest
from scipy.special import sph_harm_y

from viperleed_jax.dense_quantum_numbers import MAXIMUM_LMAX
from viperleed_jax.gaunt_coefficients import fetch_stored_gaunt_coeffs

# All (l, m) up to MAXIMUM_LMAX
_L, _M = np.array(
    [(l, m) for l in range(MAXIMUM_LMAX + 1) for m in range(-l, l + 1)]
).T

_fetch_all = jax.jit(jax.vmap(fetch_stored_gaunt_coeffs))


@pytest.fixture(scope='module')
def quadrature():
    """Return cos(theta) and weights for the integration over the sphere.

    Gauss-Legendre quadrature with n points is exact for polynomials up to
    degree 2n-1. If m1 + m2 + m3 = 0, the product of three spherical harmonics
    does not depend on phi, and is a polynomial in cos(theta) of a degree up
    to l1 + l2 + l3 <= 4*MAXIMUM_LMAX.
    """
    cos_theta, weights = np.polynomial.legendre.leggauss(2 * MAXIMUM_LMAX + 1)
    return cos_theta, 2 * np.pi * weights


@pytest.fixture(scope='module')
def products(quadrature):
    """Return weights * Y_{l1,m1} * Y_{l2,m2} for all pairs of (l, m)."""
    cos_theta, weights = quadrature
    # Real, as phi = 0
    y_lm = sph_harm_y(_L[:, None], _M[:, None], np.arccos(cos_theta), 0.0).real
    return weights * y_lm[:, None, :] * y_lm[None, :, :]


@pytest.mark.parametrize('l3', range(2 * MAXIMUM_LMAX + 1))
def test_gaunt_coefficients_equal_integral(l3, quadrature, products):
    """Compare all coefficients to the integral of spherical harmonics."""
    cos_theta, _ = quadrature
    m3 = -(_M[:, None] + _M[None, :])

    y_l3 = np.array(
        [
            sph_harm_y(l3, m, np.arccos(cos_theta), 0.0).real
            for m in range(-l3, l3 + 1)
        ]
    )
    exists = abs(m3) <= l3
    expected = np.zeros(m3.shape)
    expected[exists] = np.einsum(
        'ij,ij->i', products[exists], y_l3[m3[exists] + l3]
    )

    l1, l2 = (x.ravel() for x in np.meshgrid(_L, _L, indexing='ij'))
    m1, m2 = (x.ravel() for x in np.meshgrid(_M, _M, indexing='ij'))
    stored = _fetch_all(l1, l2, np.full_like(l1, l3), m1, m2, m3.ravel())
    np.testing.assert_allclose(stored, expected.ravel(), rtol=0, atol=1e-12)

    # The coefficients do not depend on the order of the arguments. Skip
    # abs(m3) > l3, as find_index checks this only for the last argument.
    valid = exists.ravel()
    reordered = _fetch_all(np.full_like(l1, l3), l1, l2, m3.ravel(), m1, m2)
    np.testing.assert_allclose(
        reordered[valid], stored[valid], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    'quantum_numbers',
    [
        pytest.param((1, 1, 2, 1, 1, 0), id='sum of m is not zero'),
        pytest.param((1, 1, 3, 0, 0, 0), id='l3 > l1 + l2'),
        pytest.param((3, 1, 1, 0, 0, 0), id='l3 < |l1 - l2|'),
        pytest.param((1, 1, 1, 0, 0, 0), id='sum of l is odd'),
    ],
)
def test_gaunt_coefficients_selection_rules(quantum_numbers):
    """Check that forbidden combinations give zero."""
    assert fetch_stored_gaunt_coeffs(*quantum_numbers) == pytest.approx(
        0.0, abs=1e-15
    )
