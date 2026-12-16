"""Module test.fixtures.base"""

from collections.abc import Iterable
from pathlib import Path

LARGE_FILE_PATH = Path(__file__).parent.parent / 'test_data' / 'large_files'

if not LARGE_FILE_PATH.exists():
    raise ValueError(f'Large file path {LARGE_FILE_PATH} does not exist')


class ComparisonTensErLEEDDeltaAmps(Iterable):
    """Delta amplitudes from TensErLEED and the parameters they belong to.

    z_parameters are the indices of the parameters for ranges along z. The
    files were recorded when an increasing z parameter still moved atoms into
    the bulk, against the direction in DISPLACEMENTS: mirror these parameters.
    The displacements in the files are in LEED coordinates and stay the same.
    """

    def __init__(self, reference_data, compare_abs, z_parameters=()):
        self.parameters = reference_data['parameters'].copy()
        for i in z_parameters:
            self.parameters[:, i] = 1 - self.parameters[:, i]
        self.expected = [
            {
                'v0r': reference_data['expected_v0r'][i],
                'vib_amplitudes': reference_data['expected_vib_amps'][i],
                'displacements': reference_data['expected_displacements'][i],
                'occ': reference_data['expected_occ'][i],
                'delta_amplitudes': reference_data[
                    'tenserleed_delta_amplitudes'
                ][i],
                'compare_abs': compare_abs,
            }
            for i in range(len(self.parameters))
        ]

    def __iter__(self):
        # Yield each set of data as a tuple
        for i in range(len(self.parameters)):
            yield (
                self.parameters[i],
                self.expected[i],
            )

    @property
    def ids(self):
        return [str(p) for p in self.parameters]
