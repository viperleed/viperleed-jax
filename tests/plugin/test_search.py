"""Tests for module viperleed_jax.plugin.search.

Everything around the search is mocked: these tests need no tensors.
Ported in part from viperleed's tests for viperleed.calc.vlj.search.
"""

__authors__ = (
    'Florian Kraushofer (@fkraushofer)',
    'Michele Riva (@michele-riva)',
)
__created__ = '2026-11-26'

import logging
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from viperleed.calc.classes.rparams.special.r_factor_type import RFactorType
from viperleed.calc.files.new_displacements.segments import SearchBlock

from viperleed_jax.plugin import search


def _result(best_r, best_x):
    """Return a fake optimizer result."""
    return SimpleNamespace(best_R=best_r,
                           best_x=np.array(best_x),
                           write_to_file=lambda _: None)


class _FakeDisplacements:
    """A DisplacementsFile with fixed search blocks."""

    def __init__(self, n_blocks, offsets=None):
        self.offsets = offsets
        self.blocks = [MagicMock(spec=SearchBlock, label=f'block_{i}')
                       for i in range(n_blocks)]
        # Other segments (e.g., loops) are not search blocks
        self.descendants = (MagicMock(name='loop'), *self.blocks)


@pytest.fixture(name='run_search')
def fixture_run_search(tmp_path, monkeypatch, mocker):
    """Return a function that runs run_search with a fake chain."""
    # pylint: disable-next=too-many-arguments
    def _run(chain, r_factor_type=RFactorType.PENDRY, offsets=None,
             n_blocks=1, n_core_blocks=None, search_index=0):
        monkeypatch.chdir(tmp_path)
        (tmp_path / 'Tensors/Tensors_001').mkdir(parents=True)
        if n_core_blocks is None:
            n_core_blocks = n_blocks
        rpars = mocker.MagicMock(TENSOR_INDEX=1, last_R=None,
                                 R_FACTOR_TYPE=r_factor_type,
                                 stored_R={}, files_to_out=set(),
                                 disp_blocks=[([], f'b{i}') for i
                                              in range(n_core_blocks)],
                                 disp_loops=[(0, 1)],
                                 search_index=search_index)
        slab = mocker.MagicMock(name='slab')
        calculator = mocker.MagicMock(name='calculator')
        _run.calculator = calculator
        calculator.R.side_effect = (
            # Integer and fractional R are the x they were called at
            lambda x, groups=None, **_: 0.5 if groups is None
            else tuple(x)
            )
        calculator.expand_params.return_value = (np.array([0.0]),)
        iterator = mocker.MagicMock(**{'__iter__.return_value': iter(
            (SimpleNamespace(name=name), result) for name, result in chain
            )})
        parameter_space = mocker.MagicMock(name='parameter_space')
        _run.parameter_space = parameter_space
        fake_plugin_modules = {
            'viperleed_jax.from_objects': {
                'setup_tl_parameter_space': mocker.MagicMock(
                    return_value=parameter_space
                    ),
                'setup_tl_calculator': mocker.MagicMock(
                    return_value=calculator
                    ),
                },
            'viperleed_jax.optimization.iterator': {
                'OptimizerIterator': mocker.MagicMock(
                    return_value=iterator
                    ),
                },
            'viperleed_jax.utils': {
                'benchmark_calculator': mocker.MagicMock(),
                'format_benchmark_results': mocker.MagicMock(
                    return_value=''
                    ),
                },
            }
        for mod_name, attrs in fake_plugin_modules.items():
            module = ModuleType(mod_name)
            module.__dict__.update(attrs)
            monkeypatch.setitem(sys.modules, mod_name, module)
        displacements = _FakeDisplacements(n_blocks, offsets)
        _run.displacements = displacements
        patches = {
            'read_displacements': lambda *_: displacements,
            'determine_integer_or_fractional': mocker.MagicMock(),
            'writeVIBROCC': mocker.MagicMock(),
            '_export_parameter_space': mocker.MagicMock(),
            }
        for name, value in patches.items():
            monkeypatch.setattr(search, name, value)
        monkeypatch.setattr(search.poscar, 'write', mocker.MagicMock())
        monkeypatch.setattr(search.copy, 'deepcopy',
                            lambda _: mocker.MagicMock(name='tmp_slab'))
        search.run_search(slab, rpars)
        final_x = [call.args[2] for call in
                   calculator.apply_to_slab.call_args_list
                   if call.args[0] is slab]
        return rpars, final_x
    return _run


class TestOptimizerChainBestResult:
    """Check that the best result of the optimizer chain is kept."""

    _chains = {
        'last worse': (
            (('CMAES', _result(0.11, [0.1, 0.2])),
             ('SLSQP', _result(0.17, [0.3, 0.4]))),
            (0.11, 0.1, 0.2),
            ),
        'last better': (
            (('CMAES', _result(0.17, [0.1, 0.2])),
             ('SLSQP', _result(0.11, [0.3, 0.4]))),
            (0.11, 0.3, 0.4),
            ),
        'three, first best': (
            (('CMAES', _result(0.11, [0.1, 0.2])),
             ('BFGS', _result(0.17, [0.3, 0.4])),
             ('SLSQP', _result(0.13, [0.5, 0.6]))),
            (0.11, 0.1, 0.2),
            ),
        'three, middle best': (
            (('CMAES', _result(0.17, [0.1, 0.2])),
             ('BFGS', _result(0.11, [0.3, 0.4])),
             ('SLSQP', _result(0.13, [0.5, 0.6]))),
            (0.11, 0.3, 0.4),
            ),
        'equal keeps earlier': (
            (('CMAES', _result(0.11, [0.1, 0.2])),
             ('SLSQP', _result(0.11, [0.3, 0.4]))),
            (0.11, 0.1, 0.2),
            ),
        'first nan': (
            (('BFGS', _result(np.nan, [0.1, 0.2])),
             ('SLSQP', _result(0.11, [0.3, 0.4]))),
            (0.11, 0.3, 0.4),
            ),
        'no step improved': (  # OptimizerIterator adds the start
            (('CMAES', _result(0.17, [0.1, 0.2])),
             ('SLSQP', _result(0.13, [0.3, 0.4])),
             ('start', _result(0.11, [0.5, 0.6]))),
            (0.11, 0.5, 0.6),
            ),
        'last nan': (
            (('CMAES', _result(0.11, [0.1, 0.2])),
             ('SLSQP', _result(np.nan, [0.3, 0.4]))),
            (0.11, 0.1, 0.2),
            ),
    }

    @pytest.mark.parametrize('chain,expect', _chains.values(), ids=_chains)
    def test_best_kept(self, chain, expect, run_search):
        """Check that the best result is stored and applied."""
        rpars, final_x = run_search(chain)
        assert rpars.stored_R['superpos'] == expect
        assert rpars.last_R == expect[0]
        assert len(final_x) == 1
        np.testing.assert_array_equal(final_x[0], expect[1:])

    @pytest.mark.parametrize('r_type', RFactorType)
    def test_rfactor_name_passed(self, run_search, r_type):
        """Check that the calculator is given the name of the R factor."""
        chain = (('CMAES', _result(0.11, [0.1, 0.2])),)
        run_search(chain, r_factor_type=r_type)
        run_search.calculator.set_rfactor.assert_called_once_with(r_type.name)


class TestSearchBlocks:
    """Check that the block selected by viperleed is optimized."""

    _chain = (('CMAES', _result(0.3, [0.1, 0.2])),)

    def test_block_count_mismatch(self, run_search):
        """Check complaints if viperleed found another number of blocks."""
        with pytest.raises(RuntimeError, match='2 search block.*found 3'):
            run_search(self._chain, n_blocks=2, n_core_blocks=3)

    def test_core_state_untouched(self, run_search):
        """Check that the search leaves blocks and loops to viperleed."""
        rpars, _ = run_search(self._chain, n_blocks=3, search_index=1)
        assert rpars.search_index == 1
        assert rpars.disp_loops == [(0, 1)]

    def test_current_block(self, run_search):
        """Check that only the current block of viperleed is optimized."""
        _, final_x = run_search(self._chain, n_blocks=3, search_index=1)
        apply_segment = run_search.parameter_space.apply_search_segment
        apply_segment.assert_called_once_with(
            run_search.displacements.blocks[1]
            )
        assert len(final_x) == 1

    def test_offsets_left_to_core(self, run_search):
        """Check that the search does not apply OFFSETS itself."""
        run_search(self._chain, offsets=object())
        run_search.parameter_space.apply_offsets.assert_not_called()


class TestFindTensors:
    """Tests for the find_tensors function."""

    @pytest.fixture(name='rpars')
    def fixture_rpars(self, tmp_path, monkeypatch):
        """Return fake parameters with home in a subfolder of tmp_path."""
        monkeypatch.chdir(tmp_path)
        home = tmp_path / 'home'
        (home / 'Tensors').mkdir(parents=True)
        return SimpleNamespace(TENSOR_INDEX=2,
                               paths=SimpleNamespace(home=home))

    def test_folder(self, rpars, tmp_path):
        """Check that an unpacked folder is found first."""
        folder = tmp_path / 'Tensors/Tensors_002'
        folder.mkdir(parents=True)
        (tmp_path / 'Tensors/Tensors_002.zip').touch()
        assert search.find_tensors(rpars).resolve() == folder

    def test_home_zip(self, rpars):
        """Check that an archive in home is found."""
        archive = rpars.paths.home / 'Tensors/Tensors_002.zip'
        archive.touch()
        assert search.find_tensors(rpars) == archive

    def test_not_found(self, rpars):
        """Check complaints when no tensors are found."""
        with pytest.raises(FileNotFoundError, match='Tensors_002'):
            search.find_tensors(rpars)


class TestExportParameterSpace:
    """Tests for the graphical export of the parameter space."""

    def test_export_called(self, mocker):
        """Check that the export writes the expected file."""
        parameter_space = mocker.MagicMock()
        search._export_parameter_space(parameter_space, 'z')
        parameter_space.graphical_export.assert_called_once_with(
            'parameter_space_z.pdf', export_options=None
            )

    _dot_errors = {
        'dot missing': FileNotFoundError('dot'),
        'dot failed': subprocess.CalledProcessError(1, 'dot'),
        }

    @pytest.mark.parametrize('error', _dot_errors.values(), ids=_dot_errors)
    def test_dot_failure_warns(self, error, mocker, caplog):
        """Check that a failure of the `dot` tool only logs a warning."""
        parameter_space = mocker.MagicMock()
        parameter_space.graphical_export.side_effect = error
        with caplog.at_level(logging.WARNING):
            search._export_parameter_space(parameter_space, 'z')
        assert 'Could not export parameter space tree view' in caplog.text

    def test_interface_mismatch_raises(self):
        """Check that a missing export method is not swallowed."""
        with pytest.raises(AttributeError):
            search._export_parameter_space(object(), 'z')
