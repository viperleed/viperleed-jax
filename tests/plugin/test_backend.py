"""Tests for module viperleed_jax.plugin.backend."""

__authors__ = ('Michele Riva (@michele-riva)',)
__created__ = '2026-12-08'

import logging
from importlib import import_module
from pathlib import Path

import pytest
from viperleed.calc.backends.errors import BackendCheckError
from viperleed.calc.classes.rparams.rparams import Rparams
from viperleed.calc.lib import dynamic_numerical_lib as dnl
from viperleed.calc.sections.run_sections import section_loop

from viperleed_jax.plugin import backend as backend_module
from viperleed_jax.plugin.backend import JaxSearch

_DISPLACEMENTS = """\
== SEARCH z

= GEO_DELTA
Ag L(1-4)   z = -0.2 0.2 0.01
"""


@pytest.fixture(name='rpars')
def fixture_rpars(tmp_path, monkeypatch):
    """Return an Rparams for a search with tensors, in tmp_path."""
    monkeypatch.chdir(tmp_path)
    tensors = tmp_path / 'Tensors'
    tensors.mkdir()
    (tensors / 'Tensors_001.zip').touch()
    rpars = Rparams()
    rpars.paths.home = tmp_path
    rpars.RUN = [3]
    return rpars


@pytest.fixture(name='spawn', autouse=True)
def fixture_spawn(mocker):
    """Pretend that multiprocessing uses the 'spawn' start method."""
    return mocker.patch.object(backend_module.mp, 'get_start_method',
                               return_value='spawn')


class TestCheck:
    """Tests for JaxSearch.check."""

    def test_ok(self, rpars):
        """Check that a valid search passes."""
        Path('DISPLACEMENTS').write_text(_DISPLACEMENTS, encoding='utf-8')
        JaxSearch().check(rpars)

    def test_bad_displacements(self, rpars):
        """Check complaints about a DISPLACEMENTS file it cannot read."""
        Path('DISPLACEMENTS').write_text('= NONSENSE\nAg = 1\n',
                                         encoding='utf-8')
        with pytest.raises(BackendCheckError, match='DISPLACEMENTS'):
            JaxSearch().check(rpars)

    _errorcalc = {  # RUN, raises
        'after search': ([3, 5], True),
        'after search and refcalc': ([1, 3, 1, 5], True),
        'before search': ([5, 3], False),
        'search only': ([1, 3], False),
        }

    @pytest.mark.parametrize('run,raises', _errorcalc.values(),
                             ids=_errorcalc)
    def test_errorcalc(self, run, raises, rpars):
        """Check that an error calculation cannot follow a jax search."""
        rpars.RUN = run
        if not raises:
            JaxSearch().check(rpars)
            return
        with pytest.raises(BackendCheckError, match='error calculation'):
            JaxSearch().check(rpars)

    def test_missing_dependency(self, rpars, mocker):
        """Check complaints about dependencies that are not installed."""
        mocker.patch.object(JaxSearch, '_dependencies', ('not_a_package_x',))
        with pytest.raises(BackendCheckError, match='not_a_package_x'):
            JaxSearch().check(rpars)

    def test_no_tensors(self, rpars):
        """Check complaints when no tensors are available."""
        (Path('Tensors') / 'Tensors_001.zip').unlink()
        with pytest.raises(BackendCheckError, match='tensors'):
            JaxSearch().check(rpars)

    def test_no_tensors_with_refcalc(self, rpars):
        """Check that no tensors are needed if a refcalc runs first."""
        (Path('Tensors') / 'Tensors_001.zip').unlink()
        rpars.RUN = [1, 3]
        JaxSearch().check(rpars)

    def test_sets_spawn(self, rpars, spawn, mocker):
        """Check that 'spawn' is selected if no method was chosen yet."""
        spawn.return_value = None
        set_method = mocker.patch.object(backend_module.mp,
                                         'set_start_method')
        JaxSearch().check(rpars)
        set_method.assert_called_once_with('spawn')

    def test_warns_fork(self, rpars, spawn, caplog):
        """Check that another start method gives a warning."""
        spawn.return_value = 'fork'
        with caplog.at_level(logging.WARNING):
            JaxSearch().check(rpars)
        assert '"spawn"' in caplog.text
        assert rpars.halt >= 1


class TestRunInterpretation:
    """Tests for the sections in RUN when the jax search is selected."""

    _select_jax = 'BACKEND search = viperleed-jax'

    def test_default_run(self, read_parameters):
        """Check that the default RUN has no delta amplitudes."""
        rpars = read_parameters(self._select_jax)
        assert 3 in rpars.RUN
        assert 2 not in rpars.RUN

    def test_explicit_deltas(self, read_parameters, caplog):
        """Check that section 2 given explicitly is skipped with a warning."""
        with caplog.at_level(logging.WARNING):
            rpars = read_parameters(self._select_jax, 'RUN = 0 2 3')
        assert rpars.RUN == [0, 3]
        assert 'not needed' in caplog.text

    def test_other_search(self, read_parameters):
        """Check that RUN is untouched if jax does not do the search."""
        rpars = read_parameters('RUN = 0-3')
        assert rpars.RUN == [0, 1, 2, 3]

    _ranges = {
        '1-3': [0, 1, 3],
        '0-3': [0, 1, 3],
        '1-3 1': [0, 1, 3, 1],
        }

    @pytest.mark.parametrize('run,expect', _ranges.items(), ids=_ranges)
    def test_range(self, run, expect, read_parameters, caplog):
        """Check that ranges skip section 2 silently."""
        with caplog.at_level(logging.WARNING):
            rpars = read_parameters(self._select_jax, f'RUN = {run}')
        assert rpars.RUN == expect
        assert not caplog.records


class TestSectionLoop:
    """Tests for running viperleed.calc sections with the jax search."""

    _module = 'viperleed.calc.sections.run_sections'

    @pytest.fixture(name='run')
    def fixture_run(self, tmp_path, monkeypatch, mocker):
        """Return a function running section_loop with fake sections."""
        for func in ('viperleed.calc.files.parameters.update',
                     f'{self._module}.cleanup',
                     f'{self._module}.move_oldruns'):
            mocker.patch(func, return_value=None)
        monkeypatch.chdir(tmp_path)  # No DISPLACEMENTS
        mocker.patch.object(JaxSearch, '_check_tensors')
        slab = mocker.MagicMock()
        slab.preprocessed = True
        slab.__iter__.return_value = []

        r_factors = iter(())

        def _fake_run_section(index, _, rpars_):
            rpars_.runHistory.append(index)
            if index == 3:  # The search sets the R factor of its block
                rpars_.last_R = next(r_factors, 0.1)
                _run.searched_blocks.append(rpars_.search_index)
        mocker.patch(f'{self._module}.run_section', _fake_run_section)

        def _run(sections, n_blocks=1, loops=(), search_r=()):
            nonlocal r_factors
            r_factors = iter(search_r)
            _run.searched_blocks = []
            rpars = Rparams()
            rpars.HALTING = 3  # Don't halt
            rpars.fileLoaded['EXPBEAMS'] = True
            rpars.BACKEND['search'] = 'viperleed-jax'
            rpars.RUN = list(sections)
            rpars.disp_blocks = [('', f'block {i}') for i in range(n_blocks)]
            rpars.disp_loops = list(loops)
            exit_code, _ = section_loop(rpars, slab)
            return exit_code, rpars.runHistory
        return _run

    _blocks = {  # n_blocks, loops, R of each search, searched blocks
        'one block': (1, (), (), [0]),
        'two blocks': (2, (), (), [0, 1]),
        # The loop repeats while its R improves (0.2 < inf), then
        # stops (0.25 > 0.2): its last block decides
        'loop': (2, ((0, 1),), (0.3, 0.2, 0.15, 0.25), [0, 1, 0, 1]),
        'loop then block': (3, ((0, 1),), (0.3, 0.2, 0.15, 0.25),
                            [0, 1, 0, 1, 2]),
        }

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    @pytest.mark.parametrize('n_blocks,loops,search_r,expect',
                             _blocks.values(), ids=_blocks)
    def test_blocks_driven_by_viperleed(self, n_blocks, loops, search_r,
                                        expect, run):
        """Check that viperleed runs the search once per block and loop."""
        exit_code, history = run([0, 3], n_blocks, loops, search_r)
        assert exit_code == 0
        assert run.searched_blocks == expect
        assert history == [0] + [3] * len(expect)

    def test_errorcalc_refused(self, run, caplog):
        """Check that nothing runs if section 5 follows a jax search."""
        exit_code, history = run([0, 1, 3, 5])
        assert exit_code == 2
        assert not history
        assert 'error calculation' in caplog.text

    def test_max_tl_displacement_refcalc(self, run, mocker):
        """Check that a refcalc, and no deltas, follow a too-large move."""
        mocker.patch(f'{self._module}._check_exceeds_tl_limit',
                     side_effect=(True, False))
        exit_code, history = run([0, 1, 3], n_blocks=2)
        assert exit_code == 0
        assert history == [0, 1, 11, 3, 1, 11, 3]

    _search_unit = {  # RUN, expected history
        'search': ([0, 3], [0, 3]),
        'refcalc and search': ([0, 1, 3], [0, 1, 11, 3]),
        'superpos dropped': ([0, 3, 31, 12], [0, 3]),
        }

    @pytest.mark.parametrize('sections,expect', _search_unit.values(),
                             ids=_search_unit)
    def test_no_superpos_after_search(self, sections, expect, run):
        """Check that superpos and R factor do not run after a search."""
        exit_code, history = run(sections)
        assert exit_code == 0
        assert history == expect

    _alone = {
        'superpos': [0, 31],
        'rfactor': [0, 12],
        'superpos after refcalc': [0, 1, 3, 1, 31],
        }

    @pytest.mark.parametrize('sections', _alone.values(), ids=_alone)
    def test_superpos_alone_refused(self, sections, run, caplog):
        """Check that sections 31 and 12 cannot run without a search."""
        exit_code, history = run(sections)
        assert exit_code == 2
        assert not history
        assert 'cannot run on its own' in caplog.text


def test_attributes():
    """Check the class attributes of JaxSearch."""
    assert JaxSearch.name == 'viperleed-jax'
    assert JaxSearch.includes_superpos_and_rfactor
    assert not JaxSearch.requires_deltas
    assert not JaxSearch.supports_domains
    assert '*_history.npz' in JaxSearch.supp_files


def test_numerical_library():
    """Check that JAX is used only in the numerical_library context."""
    jax_numpy = import_module('jax.numpy')
    before = {name: getattr(dnl, name) for name in dnl.SWAPPABLE}
    assert dnl.xp is not jax_numpy
    with JaxSearch().numerical_library():
        assert dnl.xp is jax_numpy
        assert all(getattr(dnl, name) is not before[name]
                   for name in dnl.SWAPPABLE)
    assert {name: getattr(dnl, name) for name in dnl.SWAPPABLE} == before


def test_numerical_library_restores_on_error():
    """Check that NumPy is restored also if an exception occurs."""
    xp_before = dnl.xp
    with pytest.raises(RuntimeError), JaxSearch().numerical_library():
        raise RuntimeError
    assert dnl.xp is xp_before


def test_run(mocker):
    """Check that run delegates to run_search."""
    run_search = mocker.patch('viperleed_jax.plugin.search.run_search')
    JaxSearch().run('slab', 'rpars')
    run_search.assert_called_once_with('slab', 'rpars')
