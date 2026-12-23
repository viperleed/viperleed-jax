"""Tests for search blocks: single ones, and several in a row.

With no reference calculation in between, a search block starts from the
result of the previous one, while its amplitudes are relative to the
reference calculation.
"""

__authors__ = ('Florian Kraushofer (@fkraushofer)',)
__created__ = '2026-12-17'

import jax
import numpy as np
import pytest
from viperleed.calc.files.new_displacements.file import DisplacementsFile

from tests.test_reference_t_matrices import _TENSORS, MIXED, _prepare_inputs
from viperleed_jax import tensor_calculator
from viperleed_jax.from_objects import (
    setup_tl_calculator,
    setup_tl_parameter_space,
)
from viperleed_jax.from_state import run_viperleed_initialization
from viperleed_jax.lib.derived_quantities import propagtor, t_matrix

PURE = """= Vibrational Amplitudes
Cu_surf = 0.101
Cu_def = 0.085

= Occupations

= Search offsets
"""

# Differences in R at the center of a block and at the end of the one
# before, from rounding only (the wave vectors have single precision)
R_ATOL = 1e-6
# Tolerance for comparing structural values, and the minimum change of R
# that an amplitude of the size used below must cause
ATOL = 1e-9
R_EFFECT = 1e-4
# Enough here, and much faster than that of the tensors
L_MAX = 3


class _Run:
    """Search blocks for Cu(111) without reference calculations."""

    def __init__(self, path, vibrocc=PURE):
        _prepare_inputs(path, vibrocc, '== SEARCH s\n= GEO_DELTA\n')
        (path / 'DISPLACEMENTS').unlink()
        with (path / 'PARAMETERS').open('a') as parameters:
            parameters.write('\nSYMMETRY_FIX = p1\n')  # allows x and y
        self.path = path
        state = run_viperleed_initialization(path)
        self.slab, self.rpars = state.slab, state.rpars
        self.calculator = None

    def block(self, lines, offsets=None):
        """Set up a block for the current slab, return its calculator."""
        path = self.path / 'DISPLACEMENTS'
        text = f'== SEARCH s\n{lines}\n'
        if offsets:
            text = f'= OFFSETS\n{offsets}\n{text}'
        path.write_text(text)
        displacements = DisplacementsFile()
        displacements.read(path)
        space = setup_tl_parameter_space(self.slab, self.rpars)
        if displacements.offsets is not None:
            space.apply_offsets(displacements.offsets)
        space.apply_search_segment(displacements.next(2.0))
        self.calculator = setup_tl_calculator(
            self.slab,
            self.rpars,
            _TENSORS,
            self.path / 'PHASESHIFTS',
            t_leed_l_max=L_MAX,
            recalculate_ref_t_matrices=True,
        )
        self.calculator.set_parameter_space(space)
        return self.calculator

    def finish(self, parameters):
        """Write the result to the slab, return R and the other values."""
        parameters = np.array(parameters, dtype=float)
        result = self.at(parameters)
        self.calculator.apply_to_slab(self.slab, self.rpars, parameters)
        return result

    def at(self, parameters):
        """Return R, displacements, vibration amplitudes, occupations."""
        _, *values = self.calculator.expand_params(parameters)
        return float(self.calculator.R(parameters)), *map(np.array, values)

    def at_center(self):
        """Return the same as `at` for the starting point of the block."""
        space = self.calculator.parameter_space
        return self.at(space.reference_parameters())

    def z(self, num):
        """Return the z position of atom `num`, away from the bulk."""
        atom = next(atom for atom in self.slab if atom.num == num)
        return (self.slab.ucell @ atom.pos)[2]

    def written(self):
        """Return vibration amplitudes and occupations per scatterer."""
        scatterers = self.calculator.parameter_space.atom_basis
        sites = [(s.atom.site, s.atom, s.element) for s in scatterers]
        return (
            [s.vibamp[el] + at.offset_vib.get(el, 0) for s, at, el in sites],
            [s.occ[el] + at.offset_occ.get(el, 0) for s, at, el in sites],
        )


@pytest.fixture(autouse=True)
def fewer_compilations(monkeypatch):
    """Compile once what the calculator compiles for each scatterer."""
    for module, name in (
        (propagtor.math, 'spherical_harmonics_components'),
        (t_matrix, 'vib_dependent_tmatrix'),
        (tensor_calculator, 'vib_dependent_tmatrix'),
    ):
        function = jax.jit(getattr(module, name), static_argnums=0)
        monkeypatch.setattr(module, name, function)


@pytest.fixture
def run(tmp_path):
    """Return a run for pure Cu."""
    return _Run(tmp_path)


@pytest.fixture
def run_mixed(tmp_path):
    """Return a run with two elements on each site."""
    return _Run(tmp_path, MIXED)


def _assert_same_point(values, expected):
    """Check R (first item) and the structure."""
    assert values[0] == pytest.approx(expected[0], abs=R_ATOL)
    for value, expected_value in zip(values[1:], expected[1:]):
        np.testing.assert_allclose(value, expected_value, atol=ATOL)


@pytest.mark.parametrize(
    'lines',
    [
        pytest.param('= VIB_DELTA\nCu_surf = -0.02 0.02', id='vib'),
        pytest.param('= VIB_DELTA\nCu* = -0.02 0.02', id='vib, all sites'),
        pytest.param(
            '= OCC_DELTA\nCu_surf = Cu 0.4 0.8, Ni 0.6 0.2', id='occ'
        ),
    ],
)
def test_block_without_geometry(run_mixed, lines):
    """Check a block without geometric displacements."""
    with_geometry = run_mixed.block(
        f'{lines}\n= GEO_DELTA\nCu_surf L(1) z = -0.05 0.05'
    )
    n_v0r, n_geometry, *_ = with_geometry.parameter_space.n_param_split
    no_displacement = np.full(n_geometry, 0.5)
    calculator = run_mixed.block(lines)
    for value in (0.5, 0.8):
        parameters = np.full(calculator.n_free_parameters, value)
        expected = with_geometry.R(
            np.insert(parameters, n_v0r, no_displacement)
        )
        assert calculator.R(parameters) == pytest.approx(expected, abs=R_ATOL)
    assert np.isfinite(calculator.grad_R(parameters)).all()


def test_unperturbed_without_geometry(run):
    """Check that zero change of the amplitudes has no effect."""
    run.block('= GEO_DELTA\nCu_surf z = -0.05 0.05')
    unperturbed, *_ = run.at_center()
    calculator = run.block('= VIB_DELTA\nCu_surf = -0.02 0.02')
    center = calculator.parameter_space.reference_parameters()
    np.testing.assert_allclose(
        calculator.delta_amplitude(center), 0, atol=ATOL
    )
    assert calculator.R(center) == pytest.approx(unperturbed, abs=R_ATOL)
    # and the amplitude has an effect
    assert abs(calculator.R(np.array([0.5, 1.0])) - unperturbed) > R_EFFECT


# How the slab gives the previous result to the next block: a slab that
# still has it, or one that is reset and has it as offsets.
HANDOVERS = [
    pytest.param(lambda _: None, id='slab'),
    pytest.param(lambda slab: slab.restoreOriState(), id='offsets'),
]
parametrize_handover = pytest.mark.parametrize('hand_over', HANDOVERS)


@parametrize_handover
@pytest.mark.parametrize(
    ('first', 'second'),
    [
        pytest.param('z = -0.02 0.08', 'x = -0.05 0.05', id='z-x'),
        pytest.param('z = -0.02 0.08', 'x = -0.03 0.05', id='z-x asymmetric'),
        pytest.param('z = -0.02 0.08', 'z = -0.03 0.05', id='z-z asymmetric'),
        pytest.param('x = -0.05 0.05', 'y = -0.05 0.05', id='x-y'),
        pytest.param('y = -0.05 0.05', 'z = -0.05 0.05', id='y-z'),
        pytest.param('xy[1 1] = -0.05 0.05', 'x = -0.05 0.05', id='xy-x'),
    ],
)
def test_start_from_geometry(run, hand_over, first, second):
    """Check the start of a block after a geometry block."""
    run.block(f'= GEO_DELTA\nCu_surf {first}')
    result = run.finish([0.6, 1.0])
    assert np.abs(result[1][0]).max() > 0.01
    hand_over(run.slab)
    run.block(f'= GEO_DELTA\nCu_surf {second}')
    _assert_same_point(run.at_center(), result)


@parametrize_handover
def test_sum_of_three_blocks(run, hand_over):
    """Check that each result counts once, with the right sign of z."""
    z_start = run.z(1)
    for n_blocks in (1, 2):
        run.block('= GEO_DELTA\nCu_surf z = -0.1 0.1')
        _, displacements, *_ = run.finish([0.5, 1.0])
        assert run.z(1) - z_start == pytest.approx(0.1 * n_blocks)
        np.testing.assert_allclose(
            displacements[0], [-0.1 * n_blocks, 0, 0], atol=ATOL
        )
        hand_over(run.slab)
    run.block('= GEO_DELTA\nCu_surf x = -0.1 0.1')
    result = run.finish([0.5, 1.0])
    np.testing.assert_allclose(result[1][0], [-0.2, 0.1, 0], atol=ATOL)
    assert run.z(1) - z_start == pytest.approx(0.2)
    atom = run.slab.atlist[0]
    assert atom.distance(atom.oriState) == pytest.approx(0.05**0.5)


def test_best_v0r_is_a_number(run):
    """Check that viperleed gets the shift of V0r as a plain number."""
    calculator = run.block('= GEO_DELTA\nCu_surf z = -0.05 0.05')
    parameters = [0.8, 0.5]
    (expected,), *_ = calculator.expand_params(parameters)
    run.finish(parameters)
    assert isinstance(run.rpars.best_v0r, float)
    assert run.rpars.best_v0r == pytest.approx(expected)


@parametrize_handover
def test_start_from_vibrations(run, hand_over):
    """Check a geometry block after a vibration block."""
    run.block('= VIB_DELTA\nCu_surf = -0.02 0.02')
    result = run.finish([0.5, 1.0])
    np.testing.assert_allclose(result[2][:2], [0.121, 0.085])
    hand_over(run.slab)
    run.block('= GEO_DELTA\nCu_def L(2) z = -0.05 0.05')
    _assert_same_point(run.at_center(), result)


def test_vibration_offset_without_range(run):
    """Check that the offset is calculated, not only written."""
    run.block('= VIB_DELTA\nCu_def L(2) = -0.02 0.02')
    expected, *_ = run.at([0.5, 1.0])
    run.block(
        '= GEO_DELTA\nCu_surf z = -0.05 0.05', offsets='vib Cu_def L(2) = 0.02'
    )
    r_factor, _, vib_amps, _ = run.at([0.5, 0.5])
    assert vib_amps[1] == pytest.approx(0.105)
    assert r_factor == pytest.approx(expected, abs=R_ATOL)


def test_start_from_occupations(run_mixed):
    """Check a geometry block after an occupation block."""
    run_mixed.block('= OCC_DELTA\nCu_surf = Cu 0.4 0.8, Ni 0.6 0.2')
    result = run_mixed.finish([0.5, 1.0, 1.0])
    assert abs(result[3][0] - 0.6) > 0.1
    run_mixed.block('= GEO_DELTA\nCu_surf z = -0.05 0.05')
    _assert_same_point(run_mixed.at_center(), result)


def test_start_after_reference_calculation(run):
    """Check that a reference calculation resets the starting point."""
    run.block('= GEO_DELTA\nCu* z = -0.1 0.1\n= VIB_DELTA\nCu* = -0.02 0.02')
    run.finish(np.linspace(0.1, 0.9, run.calculator.n_free_parameters))
    for item in (*run.slab, *run.slab.sitelist):
        item.oriState = None  # as after a reference calculation
    vib_amp = run.slab.atlist[0].site.vibamp['Cu']
    run.block('= GEO_DELTA\nCu_surf z = -0.1 0.1')
    _, displacements, vib_amps, _ = run.at_center()
    np.testing.assert_allclose(displacements, 0, atol=1e-12)
    assert vib_amps[0] == pytest.approx(vib_amp)


@parametrize_handover
def test_different_atoms_at_one_site(run_mixed, hand_over):
    """Check that the slab keeps the values of each atom and element."""
    slab = run_mixed.slab
    start = {atom.num: slab.ucell @ atom.pos for atom in slab}
    run_mixed.block(
        '= GEO_DELTA\nCu_def L(2-3) z = -0.1 0.1\n'
        '= VIB_DELTA\nCu_def L(2-3) = -0.02 0.02'
    )
    n_parameters = run_mixed.calculator.n_free_parameters
    result = run_mixed.finish(np.linspace(0.1, 0.9, n_parameters))

    vib_amps, occupations = run_mixed.written()
    np.testing.assert_allclose(vib_amps, result[2], atol=ATOL)
    np.testing.assert_allclose(occupations, result[3], atol=ATOL)
    scatterers = run_mixed.calculator.parameter_space.atom_basis
    for scatterer, (z, x, y) in zip(scatterers, result[1]):
        atom = scatterer.atom
        moved = slab.ucell @ atom.pos - start[atom.num]
        # z of the offset is positive into the bulk
        moved += atom.offset_geo[scatterer.element] * (1, 1, -1)
        np.testing.assert_allclose(moved, (x, y, -z), atol=ATOL)

    hand_over(slab)
    run_mixed.block('= GEO_DELTA\nCu_surf x = -0.1 0.1')
    _assert_same_point(run_mixed.at_center(), result)

    # a second block replaces the offsets of the first
    run_mixed.block('= VIB_DELTA\nCu_def L(2-3) = -0.03 0.03')
    n_parameters = run_mixed.calculator.n_free_parameters
    result = run_mixed.finish(np.linspace(0.8, 0.2, n_parameters))
    vib_amps, occupations = run_mixed.written()
    np.testing.assert_allclose(vib_amps, result[2], atol=ATOL)
    np.testing.assert_allclose(occupations, result[3], atol=ATOL)


def test_element_absent_at_one_site(tmp_path):
    """Check that an element at occupation zero keeps a finite amplitude."""
    run = _Run(tmp_path, MIXED.replace('Cu 0.6, Ni 0.4', 'Cu 1.0, Ni 0.0'))
    run.block('= GEO_DELTA\nCu_surf z = -0.05 0.05')
    run.finish(np.full(run.calculator.n_free_parameters, 0.5))
    site = run.slab.atlist[0].site
    assert site.occ['Ni'] == 0
    assert np.isfinite(list(site.vibamp.values())).all()


def test_different_occupations_at_one_site(run_mixed):
    """Check the start from different occupations of atoms at one site."""
    run_mixed.block('= OCC_DELTA\nCu_def L(2) = Cu 0.6 0.9, Ni 0.4 0.1')
    result = run_mixed.finish([0.5, 1.0, 1.0])
    _, occupations = run_mixed.written()
    np.testing.assert_allclose(occupations, result[3], atol=ATOL)
    run_mixed.block('= GEO_DELTA\nCu_surf x = -0.1 0.1')
    _assert_same_point(run_mixed.at_center(), result)

    # a second block replaces the offsets of the first
    run_mixed.block('= OCC_DELTA\nCu_def L(2) = Cu 0.5 0.8, Ni 0.5 0.2')
    result = run_mixed.finish([0.5, 0.3, 0.7])
    _, occupations = run_mixed.written()
    np.testing.assert_allclose(occupations, result[3], atol=ATOL)


def test_linked_after_different_displacements(run):
    """Check atoms that are linked, but have moved differently before."""
    run.block('= GEO_DELTA\nCu_def L(2) z = -0.1 0.1')
    result = run.finish([0.5, 1.0])
    calculator = run.block(
        '= GEO_DELTA\nCu_def L(2-3) xy[1 0] = -0.1 0.1\n'
        '= CONSTRAIN\ngeo Cu_def L(2) = Cu_def L(3)'
    )
    _assert_same_point(run.at_center(), result)
    with_symmetry = calculator.R(np.array([0.5, 0.8]))
    calculator.use_symmetry = False
    calculator.set_parameter_space(calculator.parameter_space)
    without_symmetry = calculator.R(np.array([0.5, 0.8]))
    assert with_symmetry == pytest.approx(without_symmetry, abs=R_ATOL)
