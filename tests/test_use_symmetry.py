"""Tests for the use_symmetry setting of the propagator calculation.

With use_symmetry, propagators are calculated only for symmetry-inequivalent
atoms and mapped to the others with a transposition and a phase factor. This
must give the same propagators, and hence delta amplitudes, as calculating
the propagator of every atom explicitly. Propagators depend on geometry only,
so the incidence direction does not enter them; R and its gradient are also
compared at oblique incidence (Fe2O3 has THETA 0.89, PHI 90).
Observed relative deviations are below 1e-15.
"""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-22'

import shutil

import jax.numpy as jnp
import numpy as np
import pytest
from viperleed.calc.files.new_displacements.file import DisplacementsFile

from tests.fixtures.base import LARGE_FILE_PATH
from tests.viper_init_states import (
    INPUTS_FE2O3_012_CONVERGED,
    INPUTS_FE3O4_111,
)
from viperleed_jax.atom_basis import AtomBasis
from viperleed_jax.from_state import calculator_from_paths
from viperleed_jax.lib.derived_quantities.propagtor import Propagators
from viperleed_jax.lib.tensor_leed.propagator import symmetry_operations
from viperleed_jax.parameter_space import ParameterSpace

_N_PARAMETER_SETS = 3
_RTOL = 1e-8
_ATOL = 1e-12  # relative to the largest element of each array
_FE3O4_TENSORS = LARGE_FILE_PATH / 'Fe3O4_111' / 'Tensors' / 'Tensors_001.zip'
_FE2O3_TENSORS = (
    LARGE_FILE_PATH / 'Fe2O3_012' / 'converged' / 'Tensors' / 'Tensors_001.zip'
)
_R_FACTOR_L_MAX = 4  # enough for the phases of m
_FE3O4_LMAX = '\nLMAX = 6 14\n'  # the highest l in the tensors
_CALCULATORS = (
    'cu_111_dynamic_l_max_calculator_with_parameter_space',
    'fe2o3_012_converged_calculator_with_parameter_space_z',
    'fe2o3_012_converged_calculator_with_parameter_space_x',
)


def _with_symmetry(calculator, use_symmetry):
    """Switch the propagator calculation of calculator, return its old state."""
    old = calculator.calc_propagators.use_symmetry
    calculator.calc_propagators.use_symmetry = use_symmetry
    return old


def _propagators(calculator, free_params, use_symmetry):
    _, geo_params, *_ = calculator._split_free_params(jnp.asarray(free_params))
    old = _with_symmetry(calculator, use_symmetry)
    try:
        energy_ids = jnp.arange(0, len(calculator.energies), 7)
        return np.asarray(calculator.calc_propagators(geo_params, energy_ids))
    finally:
        _with_symmetry(calculator, old)


def _delta_amplitudes(calculator, free_params, use_symmetry):
    old = _with_symmetry(calculator, use_symmetry)
    try:
        return np.asarray(calculator.delta_amplitude(free_params))
    finally:
        _with_symmetry(calculator, old)


def _random_parameters(calculator, rng):
    return rng.uniform(
        0.1, 0.9, size=(_N_PARAMETER_SETS, calculator.n_free_parameters)
    )


def assert_close(actual, expected):
    scale = np.abs(expected).max()
    np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=_ATOL * scale)


@pytest.fixture(name='calculator', params=_CALCULATORS)
def fixture_calculator(request):
    """Return a calculator with a parameter space of symmetry-linked atoms."""
    return request.getfixturevalue(request.param)


class TestUseSymmetry:
    """Compare results with and without the use of symmetry."""

    def test_propagators(self, calculator, rng):
        for params in _random_parameters(calculator, rng):
            assert_close(
                _propagators(calculator, params, True),
                _propagators(calculator, params, False),
            )

    def test_delta_amplitudes(self, calculator, rng):
        for params in _random_parameters(calculator, rng):
            assert_close(
                _delta_amplitudes(calculator, params, True),
                _delta_amplitudes(calculator, params, False),
            )

    def test_wrong_symmetry_operation_detected(self, calculator, rng):
        """Corrupting the operation of one atom must make the check fail.

        The transposition flags cannot be tested the same way: the atoms move
        only along x or only along z here. For displacements in the xz plane,
        the mirrored propagator equals its transpose, so a wrong flag has no
        effect. With a y component it does: test_constrained_link, the pg
        case of test_r_factor_and_gradient, and the Pt(111) slab in
        test_symmetry_rotation_phases.py detect missing transpositions.
        """
        context = calculator.calc_propagators.context
        original = jnp.asarray(context.symmetry_operations)
        flat = np.asarray(original).reshape(len(original), -1)
        candidates = np.flatnonzero(~np.isclose(flat, 1).all(axis=1))
        if not len(candidates):
            pytest.skip('All atoms have the trivial symmetry operation')
        params = _random_parameters(calculator, rng)[0]
        reference = _propagators(calculator, params, False)
        context.symmetry_operations = original.at[candidates[:1]].multiply(-1)
        try:
            with pytest.raises(AssertionError):
                assert_close(_propagators(calculator, params, True), reference)
        finally:
            context.symmetry_operations = original


@pytest.mark.parametrize(
    'inputs, tensors, settings',
    (
        pytest.param(
            INPUTS_FE3O4_111, _FE3O4_TENSORS, _FE3O4_LMAX, id='p3m1'
        ),
        pytest.param(
            INPUTS_FE3O4_111,
            _FE3O4_TENSORS,
            f'{_FE3O4_LMAX}SYMMETRY_FIX = p3\n',
            id='p3',
        ),
        pytest.param(
            INPUTS_FE2O3_012_CONVERGED, _FE2O3_TENSORS, '', id='pg-oblique'
        ),
    ),
)
def test_r_factor_and_gradient(inputs, tensors, settings, tmp_path):
    """R and its gradient do not depend on use_symmetry.

    All L1-2 atoms are free. The Fe3O4(111) slab is p3m1. With its symmetry
    reduced to p3, atoms are linked by 120-degree rotations instead of
    projections. Fe2O3(012) is pg, with atoms linked by a glide plane, and
    has oblique incidence. The free parameters of the parameter tree preserve
    the symmetry of the slab, so the random (seeded) point used here is a
    displacement that keeps it.
    """
    shutil.copytree(inputs, tmp_path, dirs_exist_ok=True)
    (tmp_path / 'DISPLACEMENTS').write_text(
        '== SEARCH s\n = GEO_DELTA\n  * L(1-2) xyz = -0.05 0.05 0.01\n'
    )
    with (tmp_path / 'PARAMETERS').open('a') as parameters:
        parameters.write(settings)
    calculator, _ = calculator_from_paths(
        tmp_path,
        tensors,
        displacements_path=tmp_path / 'DISPLACEMENTS',
        t_leed_l_max=_R_FACTOR_L_MAX,
    )
    params = np.random.default_rng(0).uniform(
        0.1, 0.9, calculator.n_free_parameters
    )
    results = []
    for use_symmetry in (True, False):
        old = _with_symmetry(calculator, use_symmetry)
        try:
            results.append(calculator.R_val_and_grad(params))
        finally:
            _with_symmetry(calculator, old)
    (r_with, grad_with), (r_without, grad_without) = results
    np.testing.assert_allclose(r_with, r_without, rtol=_RTOL)
    assert_close(np.asarray(grad_with), np.asarray(grad_without))


def _fe2o3_propagators(state, block, path):
    """Return propagators of Fe2O3(012) (pg) and geometry parameters.

    The parameters are a random (seeded) point of the search block.
    """
    path.write_text(f'== SEARCH s\n{block}\n')
    displacements = DisplacementsFile()
    displacements.read(path)
    slab, rpars = state
    space = ParameterSpace(AtomBasis(slab), rpars)
    space.apply_search_segment(displacements.next(0.9))
    propagators = Propagators(
        space,
        kappa=np.array([1.1, 1.3]),
        energies=np.arange(2.0),
        batch_energies=1,
        batch_atoms=1,
        max_l_max=2,
        use_symmetry=True,
    )
    geo_params = np.random.default_rng(0).uniform(
        0.1, 0.9, space.n_param_split[1]
    )
    return propagators, jnp.asarray(geo_params)


def _with_and_without_symmetry(propagators, geo_params):
    results = []
    for use_symmetry in (True, False):
        propagators.use_symmetry = use_symmetry
        results.append(np.asarray(propagators(geo_params, jnp.arange(2))))
    return results


@pytest.mark.parametrize(
    'matrix',
    (
        pytest.param('[1 0 0] [0 1 0] [0 0 -1]', id='invert z'),
        pytest.param('[1 0 0.5] [0 1 0] [0 0 1]', id='z to x'),
        pytest.param('[1 0 0] [0 1 0] [0.5 0 1]', id='x to z'),
        pytest.param('[1 0.5 0] [0 1 0] [0 0 1]', id='in-plane shear'),
        pytest.param('[0.5 0 0] [0 0.5 0] [0 0 0.5]', id='scaled'),
    ),
)
def test_constrained_link(
    matrix, fe2o3_012_converged_state_after_init, tmp_path
):
    """Atoms linked by any matrix given in CONSTRAIN get correct propagators.

    None of these matrices corresponds to a symmetry operation that maps the
    propagator of one atom onto that of the other.
    """
    propagators, geo_params = _fe2o3_propagators(
        fe2o3_012_converged_state_after_init,
        '= GEO_DELTA\nFe 1 xyz = -0.05 0.15\n'
        f'= CONSTRAIN\ngeo Fe 3 = [{matrix}] Fe 1',
        tmp_path / 'DISPLACEMENTS',
    )
    assert_close(*_with_and_without_symmetry(propagators, geo_params))


def test_link_orthogonal_within_tolerance(
    fe2o3_012_converged_state_after_init, tmp_path
):
    """A link that is accepted as orthogonal works, to its own accuracy."""
    scale = 1 + 8e-9
    propagators, geo_params = _fe2o3_propagators(
        fe2o3_012_converged_state_after_init,
        '= GEO_DELTA\nFe 1 xyz = -0.05 0.15\n= CONSTRAIN\n'
        f'geo Fe 3 = [[{scale:.9f} 0 0] [0 {scale:.9f} 0] [0 0 1]] Fe 1',
        tmp_path / 'DISPLACEMENTS',
    )
    assert len(propagators.dynamic_reference_nodes) == 1
    np.testing.assert_allclose(
        *_with_and_without_symmetry(propagators, geo_params),
        rtol=0,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    ('start_is_linked', 'n_references'),
    (
        pytest.param(True, 1, id='linked start'),
        pytest.param(False, 2, id='independent start'),
    ),
)
@pytest.mark.parametrize(
    'matrix',
    (
        pytest.param('[1 0 0] [0 1 0] [0 0 1]', id='identity'),
        pytest.param('[1 0 0] [0 -1 0] [0 0 1]', id='mirror'),
        pytest.param('[0 -1 0] [1 0 0] [0 0 1]', id='rotation'),
    ),
)
def test_linked_groups(
    matrix,
    start_is_linked,
    n_references,
    fe2o3_012_converged_state_after_init,
    monkeypatch,
    tmp_path,
):
    """Symmetry groups linked in CONSTRAIN get correct propagators.

    Fe 1 and Fe 3 each have a partner by the glide plane. The link makes all
    four atoms share one propagator, if they also started from displacements
    with this relation. Otherwise, only the partners share theirs.
    """
    state = fe2o3_012_converged_state_after_init
    path = tmp_path / 'DISPLACEMENTS'
    ranges = '= GEO_DELTA\nFe 1 xyz = -0.05 0.15'
    linked = f'{ranges}\n= CONSTRAIN\ngeo Fe 3 = [{matrix}] Fe 1'
    independent = f'{ranges}\nFe 3 xyz = -0.05 0.15'

    # Start from a point of a previous block
    previous, params = _fe2o3_propagators(
        state, linked if start_is_linked else independent, path
    )
    starts = np.asarray(previous.tree(0.5 * params))
    for leaf, start in zip(previous.tree.leaves, starts):
        z, x, y = start
        monkeypatch.setitem(
            leaf.atom.atom.offset_geo, leaf.element, np.array([x, y, z])
        )

    propagators, geo_params = _fe2o3_propagators(state, linked, path)
    np.testing.assert_allclose(
        [leaf.starting_value for leaf in propagators.tree.leaves], starts
    )
    assert len(propagators.dynamic_reference_nodes) == n_references
    displacements = np.asarray(propagators.tree(geo_params))
    moving = propagators.is_dynamic_propagator
    assert np.count_nonzero(moving) == 4
    assert np.abs(displacements[moving]).min() > 1e-3
    assert np.abs(starts[moving]).min() > 1e-3
    assert_close(*_with_and_without_symmetry(propagators, geo_params))


def test_scaling_operation_rejected():
    """An in-plane operation that scales displacements has no tensor."""
    with pytest.raises(ValueError, match='determinant'):
        symmetry_operations(2, 0.5 * np.eye(2))
