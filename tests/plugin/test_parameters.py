"""Tests for module viperleed_jax.plugin.parameters."""

__authors__ = ('Michele Riva (@michele-riva)',)
__created__ = '2026-12-08'

import copy
import logging

import pytest
from viperleed.calc.classes.rparams.rparams import Rparams
from viperleed.calc.files.parameters.errors import (
    ParameterError,
    ParameterNumberOfInputsError,
    ParameterRangeError,
    ParameterUnknownFlagError,
    ParameterValueError,
)

from viperleed_jax.plugin.parameters import (
    DEFAULTS,
    JaxParameters,
    get_settings,
)

_SELECT_JAX = 'BACKEND search = viperleed-jax'


class TestGetSettings:
    """Tests for the get_settings function."""

    def test_defaults(self):
        """Check that defaults are given to a fresh Rparams."""
        rpars = Rparams()
        settings = get_settings(rpars)
        assert settings == DEFAULTS
        assert rpars.backend_settings['viperleed-jax'] is settings

    def test_defaults_not_shared(self):
        """Check that changing settings does not change the defaults."""
        defaults = copy.deepcopy(DEFAULTS)
        first, second = get_settings(Rparams()), get_settings(Rparams())
        first['VLJ_ALGO']['CMAES']['pop'] = 3
        first['VLJ_BATCH']['atoms'] = 3
        assert second == defaults
        assert defaults == DEFAULTS

    def test_keeps_values(self):
        """Check that values already set are kept."""
        rpars = Rparams()
        get_settings(rpars)['VLJ_BATCH'] = {'atoms': 2, 'energies': 3}
        assert get_settings(rpars)['VLJ_BATCH'] == {'atoms': 2,
                                                    'energies': 3}


class TestInterpret:
    """Tests for interpreting the parameters from a PARAMETERS file."""

    def test_algorithms(self, read_parameters):
        """Check assignment of the algorithms of VLJ_ALGO."""
        rpars = read_parameters(_SELECT_JAX, 'VLJ_ALGO = cmaes, BFGS')
        algo = rpars.backend_settings['viperleed-jax']['VLJ_ALGO']
        assert algo['algorithms'] == ['CMAES', 'BFGS']
        assert algo['CMAES'] == DEFAULTS['VLJ_ALGO']['CMAES']

    def test_algorithm_settings(self, read_parameters):
        """Check assignment of the settings of an algorithm."""
        rpars = read_parameters(_SELECT_JAX,
                                'VLJ_ALGO = SLSQP',
                                'VLJ_ALGO CMAES = pop 20, gens 50, tol 1e-2',
                                'VLJ_ALGO SLSQP = grad false')
        algo = rpars.backend_settings['viperleed-jax']['VLJ_ALGO']
        assert algo['algorithms'] == ['SLSQP']
        assert algo['CMAES'] == {'convergence_gens': 5, 'ftol': 1e-2,
                                 'max_gens': 50, 'pop': 20}
        assert algo['SLSQP'] == {'grad': False, 'grad_damping': 0.1}

    @pytest.mark.parametrize('flag', ('grad', 'use_grad'))
    def test_algorithm_lbfgsb(self, flag, read_parameters):
        """Check assignment of LBFGSB and of its setting."""
        rpars = read_parameters(_SELECT_JAX,
                                'VLJ_ALGO = CMAES, LBFGSB',
                                f'VLJ_ALGO LBFGSB = {flag} false')
        algo = rpars.backend_settings['viperleed-jax']['VLJ_ALGO']
        assert algo['algorithms'] == ['CMAES', 'LBFGSB']
        assert algo['LBFGSB'] == {'grad': False}

    def test_alias(self, read_parameters):
        """Check that VLJ_ALGORITHM is an alias of VLJ_ALGO."""
        rpars = read_parameters(_SELECT_JAX, 'VLJ_ALGORITHM = BFGS')
        settings = rpars.backend_settings['viperleed-jax']
        assert settings['VLJ_ALGO']['algorithms'] == ['BFGS']

    def test_batch(self, read_parameters):
        """Check assignment of VLJ_BATCH, also over several lines."""
        rpars = read_parameters(_SELECT_JAX,
                                'VLJ_BATCH = energies 4',
                                'VLJ_BATCH = a 2')
        batch = rpars.backend_settings['viperleed-jax']['VLJ_BATCH']
        assert batch == {'atoms': 2, 'energies': 4}

    def test_config(self, read_parameters):
        """Check assignment of VLJ_CONFIG."""
        rpars = read_parameters(
            _SELECT_JAX,
            'VLJ_CONFIG = precondition false, recalc true, lmax 4',
            'VLJ_CONFIG = preopt False, occ project',
            )
        config = rpars.backend_settings['viperleed-jax']['VLJ_CONFIG']
        assert config == {
            'occ_norm': 'project',
            'precondition': False,
            'preoptimize_v0r': False,
            'recalc_ref_t_matrices': True,
            't-leed-l_max': 4,
            'use_symmetry': True,
            }

    def test_defaults_when_not_given(self, read_parameters):
        """Check that defaults are set if the plugin is selected."""
        rpars = read_parameters(_SELECT_JAX)
        assert rpars.backend_settings['viperleed-jax'] == DEFAULTS

    @pytest.mark.parametrize('algo', ('SLSQP', 'BFGS'))
    def test_grad_damping_deprecated(self, algo, read_parameters, caplog):
        """Check that grad_damping warns that it has no effect."""
        with caplog.at_level(logging.WARNING):
            read_parameters(_SELECT_JAX, f'VLJ_ALGO {algo} = grad_damping 0.5')
        warnings = [r for r in caplog.records if 'grad_damping' in r.message]
        assert len(warnings) == 1
        assert 'no effect' in warnings[0].message

    def test_not_selected(self, read_parameters, caplog):
        """Check that parameters are ignored without the jax backend."""
        with caplog.at_level(logging.WARNING):
            rpars = read_parameters('VLJ_BATCH = energies 4')
        assert 'viperleed-jax' not in rpars.backend_settings
        assert 'VLJ_BATCH is ignored' in caplog.text

    _invalid = {
        'algo unknown': ('VLJ_ALGO = NELDER', ParameterValueError),
        'algo too many': ('VLJ_ALGO = CMAES, BFGS, SLSQP',
                          ParameterNumberOfInputsError),
        'algo unknown flag': ('VLJ_ALGO NELDER = pop 3',
                              ParameterUnknownFlagError),
        'algo unknown setting': ('VLJ_ALGO CMAES = grad true',
                                 ParameterUnknownFlagError),
        'algo no damping': ('VLJ_ALGO LBFGSB = grad_damping 0.5',
                            ParameterUnknownFlagError),
        'algo bad value': ('VLJ_ALGO CMAES = pop many', ParameterValueError),
        'algo bad bool': ('VLJ_ALGO BFGS = grad maybe', ParameterValueError),
        'batch zero': ('VLJ_BATCH = energies 0', ParameterRangeError),
        'batch negative': ('VLJ_BATCH = atoms -2', ParameterRangeError),
        'batch flag': ('VLJ_BATCH = beams 2', ParameterUnknownFlagError),
        'batch no pair': ('VLJ_BATCH = energies', ParameterNumberOfInputsError),
        'config occ_norm': ('VLJ_CONFIG = occ_norm squash',
                            ParameterValueError),
        'config bool': ('VLJ_CONFIG = precondition 2', ParameterValueError),
    }

    @pytest.mark.parametrize('line,exc', _invalid.values(), ids=_invalid)
    def test_invalid(self, line, exc, read_parameters):
        """Check complaints about invalid assignments."""
        with pytest.raises(exc):
            read_parameters(_SELECT_JAX, line)
        assert issubclass(exc, ParameterError)


def test_declarations():
    """Check the declarations of JaxParameters."""
    assert JaxParameters.name == 'viperleed-jax'
    assert set(JaxParameters.defaults) == set(JaxParameters.parameters)
