import numpy as np
import pytest

from viperleed_jax import dense_quantum_numbers


def test_correct_stored_quantum_numbers():
    """"""
    expected_qns = dense_quantum_numbers._dense_quantum_numbers(
        2 * dense_quantum_numbers.MAXIMUM_LMAX
    )
    assert (
        expected_qns == dense_quantum_numbers._FULL_DENSE_QUANTUM_NUMBERS
    ).all()  # int comparison


@pytest.mark.parametrize(
    'l_max', range(2 * dense_quantum_numbers.MAXIMUM_LMAX + 1)
)
def test_dense_quantum_number_order(l_max):
    """Check the order (0, 0), (1, -1), (1, 0), (1, 1), (2, -2), ..."""
    expected_l, expected_m = np.array(
        [(l, m) for l in range(l_max + 1) for m in range(-l, l + 1)]
    ).T

    # For each (l, m)
    np.testing.assert_array_equal(
        dense_quantum_numbers.DENSE_L[l_max], expected_l
    )
    np.testing.assert_array_equal(
        dense_quantum_numbers.DENSE_M[l_max], expected_m
    )
    np.testing.assert_array_equal(
        dense_quantum_numbers.MINUS_ONE_POW_M[l_max],
        np.where(expected_m % 2, -1, 1),
    )

    # For each pair of (l, m) in the rows and (l', m') in the columns
    l, lp, m, mp = np.moveaxis(
        dense_quantum_numbers.DENSE_QUANTUM_NUMBERS[l_max], -1, 0
    )
    n_lm = (l_max + 1) ** 2
    assert l.shape == (n_lm, n_lm)
    assert (l == expected_l[:, None]).all()
    assert (lp == expected_l[None, :]).all()
    assert (m == expected_m[:, None]).all()
    assert (mp == expected_m[None, :]).all()


def test_map_l_array_to_compressed_quantum_index_mapping():
    # Define your test case here
    input = np.array([1.0, 2.0, 3.0])
    mapped = dense_quantum_numbers.map_l_array_to_compressed_quantum_index(
        input, 2
    )
    assert mapped == pytest.approx(
        np.array([1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0])
    )


def test_map_l_array_to_compressed_quantum_index_raise():
    # input array with wrong shape
    input = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError):
        dense_quantum_numbers.map_l_array_to_compressed_quantum_index(input, 10)
