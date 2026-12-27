from pathlib import Path

import jax
import numpy as np
import pytest
from viperleed.calc.lib.matrix import rotation_matrix_order

from viperleed_jax.atomic_units import kappa
from viperleed_jax.lib.math import EPS, spherical_harmonics_components
from viperleed_jax.lib.tensor_leed.propagator import (
    calc_propagator,
    symmetry_operations,
)


@pytest.fixture(scope='session')
def stored_propagator_reference_values():
    file = (
        Path(__file__).parent.parent.parent
        / 'test_data'
        / 'reference_values'
        / 'propagator_reference_values.npz'
    )
    return (
        np.load(file)['values_l_max_18_e_1e0_v_imag_1e0'],
        18,
        1.0,
        1.0,
    )


@pytest.fixture(scope='session')
def stored_propagator_kappa_jacobians():
    file = (
        Path(__file__).parent.parent.parent
        / 'test_data'
        / 'reference_values'
        / 'propagator_reference_values.npz'
    )
    return (
        np.load(file)['energy_jac_values_l_max_8_e_1e0j_v_imag_1e0'],
        8,
        1.0 + 0.0j,
        1.0,
    )


@pytest.fixture(scope='session')
def stored_propagator_disp_jacobians():
    file = (
        Path(__file__).parent.parent.parent
        / 'test_data'
        / 'reference_values'
        / 'propagator_reference_values.npz'
    )
    return (
        np.load(file)['displacement_jac_values_l_max_8_e_1e0_v_imag_1e0'],
        8,
        1.0 + 0.0j,
        1.0,
    )


JIT_CALC_PROPAGATOR = jax.jit(calc_propagator, static_argnums=(0,))
JIT_JAC_KAPPA_CALC_PROPAGATOR = jax.jit(
    jax.jacfwd(calc_propagator, argnums=3, holomorphic=True),
    static_argnums=(0,),
)


def _propagator_of_displacement(l_max, vec, kappa):
    """Return the propagator, with the harmonics calculated from vec."""
    # The harmonics depend on vec: derivatives must include them
    components = spherical_harmonics_components(l_max, vec)
    return calc_propagator(l_max, vec, components, kappa)


def _abs_propagator_of_displacement(l_max, vec, kappa):
    return abs(_propagator_of_displacement(l_max, vec, kappa))


JIT_PROPAGATOR_OF_DISP = jax.jit(
    _propagator_of_displacement, static_argnums=(0,)
)
JIT_JAC_DISP = jax.jit(
    jax.jacfwd(_propagator_of_displacement, argnums=1), static_argnums=(0,)
)
JIT_JAC_ABS_DISP = jax.jit(
    jax.jacfwd(_abs_propagator_of_displacement, argnums=1), static_argnums=(0,)
)

TEST_DISP_VECTORS = (
    np.array([0.1, 0.0, 0.0]),
    np.array([0.0, 0.1, 0.0]),
    np.array([0.0, 0.0, 0.1]),
    np.array([0.1, 0.1, 0.0]),
    np.array([0.1, 0.0, 0.1]),
    np.array([0.1, 0.1, 0.1]),
    np.array([-0.1, 0.0, 0.0]),
    np.array([-0.1, -0.1, 0.0]),
    np.array([0.0, -0.1, 0.1]),
    np.array([1.0, 0.0, 0.0]),
    np.array([1.0, 2.0, 3.0]),
    np.array([1e-3, 1e-3, 1e-3]),
    np.array([1e-4, 1e-4, 1e-4]),
    np.array([1e-5, 1e-5, 1e-5]),
    np.array([1e-6, 1e-6, 1e-6]),
)


class TestPropagator:
    # Propagators for a vanishing displacement should always yield the
    # identity matrix
    @pytest.mark.parametrize('l_max', range(5, 18))
    def test_propagator_zero_displacement(self, l_max):
        disp_vector = np.array([0.0, 0.0, 0.0])
        sp_harm_components = spherical_harmonics_components(l_max, disp_vector)
        sp_harm_components = spherical_harmonics_components(l_max, disp_vector)
        propagator = calc_propagator(
            l_max, disp_vector, sp_harm_components, kappa(1.0, 1.0)
        )
        assert propagator == pytest.approx(
            np.identity((l_max + 1) ** 2), abs=1e-8
        )

    @pytest.mark.parametrize('disp_vector', list(enumerate(TEST_DISP_VECTORS)))
    def test_with_displacement(
        self, disp_vector, stored_propagator_reference_values
    ):
        """Check that the propagator gives the expected result."""
        n_vector, disp_vector = disp_vector
        (
            stored_propagators,
            l_max,
            energy,
            v_imag,
        ) = stored_propagator_reference_values
        reference_value = stored_propagators[n_vector]
        # spherical harmonics components
        sp_harm_components = spherical_harmonics_components(l_max, disp_vector)
        # calculate the propagator
        propagator = calc_propagator(
            l_max, disp_vector, sp_harm_components, kappa(energy, v_imag)
        )
        assert propagator == pytest.approx(
            reference_value, rel=1e-6, abs=1e-8, nan_ok=True
        )

    @pytest.mark.parametrize('disp_vector', list(enumerate(TEST_DISP_VECTORS)))
    def test_jit(self, disp_vector, stored_propagator_reference_values):
        """Check if the jit compiled function gives the same result."""
        n_vector, disp_vector = disp_vector
        (
            stored_propagators,
            l_max,
            energy,
            v_imag,
        ) = stored_propagator_reference_values
        reference_value = stored_propagators[n_vector]
        sp_harm_components = spherical_harmonics_components(l_max, disp_vector)
        # calculate the propagator
        propagator = JIT_CALC_PROPAGATOR(
            l_max, disp_vector, sp_harm_components, kappa(energy, v_imag)
        )
        assert propagator == pytest.approx(
            reference_value, rel=1e-6, abs=1e-8, nan_ok=True
        )

    @pytest.mark.parametrize('disp_vector', list(enumerate(TEST_DISP_VECTORS)))
    def test_kappa_jacobian(
        self, disp_vector, stored_propagator_kappa_jacobians
    ):
        """Check the derivative with respect to the wave number kappa."""
        n_vector, disp_vector = disp_vector
        (
            stored_propagators,
            l_max,
            energy,
            v_imag,
        ) = stored_propagator_kappa_jacobians
        reference_value = stored_propagators[n_vector]
        # spherical harmonics components
        sp_harm_components = spherical_harmonics_components(l_max, disp_vector)

        # calculate the propagator
        propagator_jac = JIT_JAC_KAPPA_CALC_PROPAGATOR(
            l_max, disp_vector, sp_harm_components, kappa(energy, v_imag)
        )
        assert propagator_jac == pytest.approx(
            reference_value, rel=1e-6, abs=1e-8
        )

    @pytest.mark.parametrize('disp_vector', list(enumerate(TEST_DISP_VECTORS)))
    def test_displacement_jacobian(
        self, disp_vector, stored_propagator_disp_jacobians
    ):
        """Compare the derivative of |propagator| to the stored one."""
        n_vector, disp_vector = disp_vector
        (
            stored_jacobians,
            l_max,
            energy,
            v_imag,
        ) = stored_propagator_disp_jacobians
        args = l_max, disp_vector, kappa(energy, v_imag)

        # The absolute value has no derivative where the propagator is zero
        # (up to rounding), see test_displacement_jacobian_finite_differences
        is_nonzero = abs(JIT_PROPAGATOR_OF_DISP(*args)) > 1e-14
        assert JIT_JAC_ABS_DISP(*args)[is_nonzero] == pytest.approx(
            stored_jacobians[n_vector][is_nonzero], rel=5e-5, abs=1e-7
        )

    @pytest.mark.parametrize(
        'disp_vector',
        [
            pytest.param(
                vector,
                marks=pytest.mark.xfail(
                    reason='In-plane derivatives of the spherical harmonics '
                    'are zero for displacements along z',
                    strict=True,
                ),
            )
            if not vector[1:].any()
            else vector
            for vector in TEST_DISP_VECTORS
        ],
        ids=str,
    )
    def test_displacement_jacobian_finite_differences(self, disp_vector):
        """Compare all elements of the derivative to central differences."""
        l_max = 8
        kappa_ = kappa(1.0, 1.0)
        step = 1e-4
        differences = [
            JIT_PROPAGATOR_OF_DISP(l_max, disp_vector + shift, kappa_)
            - JIT_PROPAGATOR_OF_DISP(l_max, disp_vector - shift, kappa_)
            for shift in step * np.eye(3)
        ]
        expected = np.stack(differences, axis=-1) / (2 * step)
        # The error of the differences is of the order of step**2 = 1e-8. EPS,
        # which `bessel` adds to its argument, changes the derivatives by
        # about EPS / |disp_vector|.
        tolerance = 1e-7 + EPS / np.linalg.norm(disp_vector)
        assert JIT_JAC_DISP(l_max, disp_vector, kappa_) == pytest.approx(
            expected, rel=0, abs=tolerance
        )


def rot_matrix(theta):
    """Return a 2D rotation matrix."""
    return np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )


def mirror_matrix(theta):
    """Return a 2D rotation matrix."""
    return np.array(
        [[np.cos(theta), np.sin(theta)], [np.sin(theta), -np.cos(theta)]]
    )


# TODO: eventually replace these with imports from Michele's guilib PlaneGroup class
TEST_PLANE_SYMMETRY_OPERATIONS = {
    # identity
    'identity': np.identity(2),
    # rotations
    'order 1': rotation_matrix_order(1),
    'order 2': rotation_matrix_order(2),
    'order -2': rotation_matrix_order(-2),
    'order 3': rotation_matrix_order(3),
    'order -3': rotation_matrix_order(-3),
    'order 4': rotation_matrix_order(4),
    'order -4': rotation_matrix_order(-4),
    'order 6': rotation_matrix_order(6),
    'order -6': rotation_matrix_order(-6),
    # mirror operations
    'mirror_Mx': np.array([[-1.0, 0.0], [0.0, 1.0]]),
    'mirror_My': np.array([[1.0, 0.0], [0.0, -1.0]]),
    'mirror_M45': np.array([[0.0, 1.0], [1.0, 0.0]]),
    'mirror_Mm45': np.array([[0.0, -1.0], [-1.0, 0.0]]),
    #'mirror_M01' : np.array([[-1., -1.], [0., 1.]]),
    #'mirror_M10' : np.array([[1., 0.], [-1., -1.]]),
    'mirror_30': mirror_matrix(np.pi / 6),
    'mirror_60': mirror_matrix(np.pi / 3),
    'mirror_90': mirror_matrix(np.pi / 2),
}


class TestSymmetryTensor:
    L_MAX = 8
    ENERGY = 1.0
    V_IMAG = 1.0

    def test_symmetry_tensor_identity(self):
        """Check that the symmetry tensor for the identity is ones."""
        symmetry_tensor, mirror_propagator = symmetry_operations(
            self.L_MAX, np.identity(2)
        )
        assert not mirror_propagator
        assert symmetry_tensor == pytest.approx(
            np.ones(((self.L_MAX + 1) ** 2, (self.L_MAX + 1) ** 2)), abs=1e-8
        )

    @pytest.mark.parametrize(
        'plane_symmetry_operation',
        TEST_PLANE_SYMMETRY_OPERATIONS.values(),
        ids=TEST_PLANE_SYMMETRY_OPERATIONS.keys(),
    )
    @pytest.mark.parametrize('disp_vector', TEST_DISP_VECTORS)
    def test_symmetry_tensor(self, plane_symmetry_operation, disp_vector):
        # add z to get full 3d symmetry operation
        # NB: coordinates are stored as (z, x, y)!
        rotation_matrix_3d = np.identity(3)
        rotation_matrix_3d[1:3, 1:3] = plane_symmetry_operation

        # apply the symmetry operation to the displacement vector
        disp_vector_sym = rotation_matrix_3d @ disp_vector

        # length should be the same
        assert np.linalg.norm(disp_vector_sym) == pytest.approx(
            np.linalg.norm(disp_vector), abs=1e-8
        )

        # calculate spherical harmonics components
        disp_components = spherical_harmonics_components(
            self.L_MAX, disp_vector
        )
        disp_sym_components = spherical_harmonics_components(
            self.L_MAX, disp_vector_sym
        )

        # calculate the propagator for both
        propagator_original = calc_propagator(
            self.L_MAX,
            disp_vector,
            disp_components,
            kappa(self.ENERGY, self.V_IMAG),
        )
        propagator_sym = calc_propagator(
            self.L_MAX,
            disp_vector_sym,
            disp_sym_components,
            kappa(self.ENERGY, self.V_IMAG),
        )

        # get symmetry operations
        symmetry_tensor, mirror_propagator = symmetry_operations(
            self.L_MAX, plane_symmetry_operation
        )

        # apply the symmetry operation to the propagator
        # (element-wise multiplication)
        mirrored_propagator = (
            propagator_original * (1 - mirror_propagator)
            + propagator_original.T * mirror_propagator
        )
        propagator_original_sym = mirrored_propagator * symmetry_tensor

        # check if the propagator is the same
        assert propagator_sym == pytest.approx(
            propagator_original_sym, abs=5e-5
        )
