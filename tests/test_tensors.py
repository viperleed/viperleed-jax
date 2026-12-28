"""Tests for reading tensor files."""

import numpy as np


class TestReadTensors:
    """Tests for the tensors of all 30 atoms read from a zip file."""

    def test_number_of_files(self, fe2o3_read_tensor_zip):
        assert len(fe2o3_read_tensor_zip) == 30

    def test_expected_attribs(self, fe2o3_read_tensor_zip):
        for tensor in fe2o3_read_tensor_zip.values():
            assert tensor.n_beams == 38
            assert tensor.n_energies == 208
            assert len(tensor.e_kin) == 208

    def test_tensors_consistent(self, fe2o3_read_tensor_zip):
        """All data that does not depend on the atom is the same."""
        first, *others = fe2o3_read_tensor_zip.values()
        assert all(first.is_consistent(other) for other in others)

    def test_tensors_differ_between_atoms(self, fe2o3_read_tensor_zip):
        first, *others = fe2o3_read_tensor_zip.values()
        assert not any(
            np.allclose(first.tensor_amps_out, other.tensor_amps_out)
            for other in others
        )
