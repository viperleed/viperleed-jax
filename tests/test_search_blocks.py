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

    def reference_calculation(self):
        """Make the current structure the reference (see refcalc.py)."""
        for item in (*self.slab, *self.slab.sitelist):
            item.oriState = None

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
        np.testing.assert_allclose(value, expected_value, atol=1e-9)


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
        calculator.delta_amplitude(center), 0, atol=1e-9
    )
    assert calculator.R(center) == pytest.approx(unperturbed, abs=R_ATOL)
    # and the amplitude has an effect
    assert abs(calculator.R(np.array([0.5, 1.0])) - unperturbed) > 1e-4
