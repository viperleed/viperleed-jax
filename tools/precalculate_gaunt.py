#!/usr/bin/env python3
# /// script
# requires-python = '>=3.11'
# dependencies = ['numpy>=2.0', 'sympy']
# ///
"""Pre-calculation of Gaunt coefficients.

This script is used to pre-calculate Gaunt coefficients that are used in the
ViPErLEED Delta-Amplitude calculation. These coefficients are somewhat
expensive to calculate, but can be easily tabulated.

The Gaunt coefficients are the integrals of products of three spherical
harmonics. Each one is the product of two Wigner 3-j symbols and a prefactor,
and the 3-j symbols are in turn directly related to the Clebsch-Gordan
coefficients (see also https://en.wikipedia.org/wiki/3-j_symbol). Note that the
terms are often used interchangeably in LEED literature.

We use the Sympy physics.wigner module to calculate the values and store them
in a compressed numpy .npz file.

Selection rules
---------------
We can make use of selection rules for the Gaunt coefficients. Non-zero values
only occur for:

1) M1 + M2 + M3 = 0
2) |L1-L2| <= L3 <= L1+L2
3) L1 + L2 + L3 is even

The first condition means that we can skip the loop over M3, as only
M3 = -M1-M2 will yield non-zero values. We can skip this dimension entirely
which reduces the memory requirements and file size significantly.
The second condition means we can reduce the range for each L3
from (0, 2*LMAX+1) to (|L1-L2|, L1+L2).
We do not make use of the third condition: the zeros for odd L1 + L2 + L3 are
part of the stored file.

We employ a compressed storage scheme based on DOI:10.1137/S1064827503422932.

This reduces the file size of the stored coefficients by about a factor of ~5
for LMAX=18. Most items of the array are still NaN or zero, so compressing the
file makes it much smaller again.

Usage
-----
This needs numpy and sympy (part of the 'dev' extra), but not viperleed_jax:

    python tools/precalculate_gaunt.py [-o OUTPUT]

With uv, there is no need to install anything first:

    uv run tools/precalculate_gaunt.py [-o OUTPUT]

The script is not part of the package on purpose: importing viperleed_jax
loads gaunt_coefficients.npz, i.e., the file that is created here. To update
the coefficients of the package, write to
src/viperleed_jax/gaunt_coefficients.npz.
"""

__authors__ = ('Alexandra Mia Imre (@alexmiame)', 'Paul Haidegger (@Paulhai7)')
__created__ = '2026-12-27'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import argparse
from pathlib import Path

import numpy as np
from sympy.physics.wigner import gaunt

# Maximum angular momentum. Must be the same as MAXIMUM_LMAX in
# viperleed_jax.dense_quantum_numbers.
LMAX = 18


def sorted_quantum_numbers(lmax):
    """Yield (l, m) for all combinations allowed by the selection rules.

    Both l and m are arrays of three items, sorted by descending l. The
    signs of m are flipped if needed, such that m[2] >= 0.
    """
    for l1 in range(lmax + 1):
        for l2 in range(lmax + 1):
            for l3 in range(abs(l1 - l2), l1 + l2 + 1):
                for m1 in range(-l1, l1 + 1):
                    for m2 in range(-l2, l2 + 1):
                        m3 = -m1 - m2
                        if abs(m3) > l3:
                            continue
                        l_unsorted = np.array([l1, l2, l3])
                        m_unsorted = np.array([m1, m2, m3])
                        sorted_indices = np.argsort(l_unsorted)[::-1]
                        l = l_unsorted[sorted_indices]
                        m = m_unsorted[sorted_indices]
                        if m[2] < 0:
                            m = -m
                        yield l, m


def storage_index(l, m):
    """Return the first index in the storage scheme for sorted l and m."""
    # The divisions are exact
    return int(
        l[0] * (6 + l[0] * (11 + l[0] * (6 + l[0]))) // 24
        + l[1] * (2 + l[1] * (3 + l[1])) // 6
        + l[2] * (l[2] + 1) // 2
        + m[2]
        + 1
    )


def calculate_compressed_gaunt(lmax):
    """Return the Gaunt coefficients up to lmax in compressed storage."""
    # First we generate the index mapping for the storage scheme:
    # the largest abs(m[1]) for each index
    index_dict = {}
    for l, m in sorted_quantum_numbers(lmax):
        index = storage_index(l, m)
        index_dict[index] = max(index_dict.get(index, 0), abs(int(m[1])))
    max_m = max(index_dict.values())

    # Now we calculate all required Gaunt coefficients, skipping those we
    # don't need.
    # Note this calculation will take ~2-3 minutes for LMAX=18.
    compressed_gaunt = np.full(
        shape=(max(index_dict) + 1, 2 * max_m + 1),
        dtype=np.float64,
        fill_value=np.nan,
    )
    compressed_gaunt[0, 0] = 0.0
    for l, m in sorted_quantum_numbers(lmax):
        index = storage_index(l, m)
        index2 = max_m + m[1]
        if np.isnan(compressed_gaunt[index, index2]):
            compressed_gaunt[index, index2] = float(gaunt(*l, *m).doit())
    return compressed_gaunt


def main():
    """Calculate the Gaunt coefficients and save them to file."""
    parser = argparse.ArgumentParser(
        description='Pre-calculate the Gaunt coefficients for viperleed_jax.'
    )
    parser.add_argument(
        '-o',
        '--output',
        type=Path,
        default=Path('gaunt_coefficients.npz'),
        help='the .npz file to write (default: %(default)s)',
    )
    file = parser.parse_args().output
    if file.suffix != '.npz':
        parser.error('OUTPUT must end with .npz')
    if not file.parent.is_dir():  # Don't fail only after the calculation
        parser.error(f'{file.parent} is not a directory')

    compressed_gaunt = calculate_compressed_gaunt(LMAX)
    # Size in memory
    print(round(compressed_gaunt.nbytes / 1024**2, 2), 'MB in memory')

    # Save to file
    np.savez_compressed(file, gaunt_coefficients=compressed_gaunt)
    # Size on disk
    print(round(file.stat().st_size / 1024**2, 2), 'MB on disk')

    # Load from file and check that it is the same
    with np.load(file) as stored:
        loaded = stored['gaunt_coefficients']
    if not np.array_equal(compressed_gaunt, loaded, equal_nan=True):
        raise RuntimeError(f'{file} differs from the calculated coefficients')
    print(f'Saved {file} ({loaded.dtype})')


if __name__ == '__main__':
    main()
