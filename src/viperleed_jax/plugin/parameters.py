"""Module parameters of viperleed_jax.plugin.

Defines JaxParameters, the parameters that viperleed-jax adds to the
PARAMETERS file of viperleed.calc: VLJ_ALGO, VLJ_BATCH, and VLJ_CONFIG.
They are used only if the viperleed-jax search backend is selected (via
BACKEND search = viperleed-jax). Their values are stored in
rpars.backend_settings['viperleed-jax'].
"""

__authors__ = (
    'Alexander M. Imre (@amimre)',
    'Michele Riva (@michele-riva)',
)
__created__ = '2026-12-08'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import logging

from viperleed.calc.files.parameters.errors import (
    ParameterHasNoValueError,
    ParameterNumberOfInputsError,
    ParameterRangeError,
    ParameterUnknownFlagError,
    ParameterValueError,
)
from viperleed.calc.files.parameters.plugin_parameters import PluginParameters

# The default values of the parameters. VLJ_ALGO holds both the
# algorithms to be used ('algorithms') and the settings of each one.
DEFAULTS = {
    'VLJ_ALGO': {
        'algorithms': ['CMAES', 'SLSQP'],
        'BFGS': {'grad': True},
        'CMAES': {
            'convergence_gens': 5,
            'ftol': 1e-3,
            'max_gens': 200,
            'pop': 30,
        },
        'LBFGSB': {'grad': True},
        'SLSQP': {'grad': True, 'grad_damping': 0.1},
    },
    'VLJ_BATCH': {'atoms': -1, 'energies': -1},
    'VLJ_CONFIG': {
        'occ_norm': 'mirror',
        'precondition': True,
        'preoptimize_v0r': True,
        'recalc_ref_t_matrices': False,
        't-leed-l_max': -1,
        'use_symmetry': True,
    },
}

# The name of the plugin, i.e., of the search backend and of the key
# of its settings in Rparams.backend_settings
PLUGIN_NAME = 'viperleed-jax'

# How many algorithms can be chained in one optimization
MAX_ALGORITHMS = 2

_LOGGER = logging.getLogger(__name__)


def get_settings(rpars):
    """Return the settings of viperleed-jax for a calculation.

    Defaults are added for the parameters that are not set yet, e.g.,
    if PARAMETERS was not interpreted with the jax backend selected.

    Parameters
    ----------
    rpars : Rparams
        The parameters of the calculation.

    Returns
    -------
    settings : dict
        The values of the parameters of viperleed-jax, keyed by
        their name. It is rpars.backend_settings['viperleed-jax'].
    """
    return JaxParameters(rpars).settings


class JaxParameters(PluginParameters):
    """The parameters of PARAMETERS that viperleed-jax adds."""

    accepts_multiple_assignments = ('VLJ_ALGO', 'VLJ_BATCH', 'VLJ_CONFIG')
    aliases = {'VLJ_ALGORITHM': 'VLJ_ALGO'}
    defaults = DEFAULTS
    name = PLUGIN_NAME
    parameters = ('VLJ_ALGO', 'VLJ_BATCH', 'VLJ_CONFIG')

    # The flags accepted in 'flag value' pairs, with their type, and
    # their aliases. For VLJ_ALGO, the flags of each algorithm.
    _algo_flags = {
        'BFGS': (
            {'grad': bool, 'grad_damping': float},
            {'use_grad': 'grad'},
        ),
        'CMAES': (
            {'convergence_gens': int, 'ftol': float, 'max_gens': int,
             'pop': int},
            {'generations': 'max_gens', 'gens': 'max_gens',
             'lookback': 'convergence_gens',
             'lookback_gens': 'convergence_gens', 'pop_size': 'pop',
             'population': 'pop', 'tol': 'ftol', 'tolerance': 'ftol'},
        ),
        'LBFGSB': ({'grad': bool}, {'use_grad': 'grad'}),
        'SLSQP': (
            {'grad': bool, 'grad_damping': float},
            {'gradient': 'grad', 'gradient_damping': 'grad_damping',
             'use_grad': 'grad'},
        ),
    }
    _batch_flags = (
        {'atoms': int, 'energies': int},
        {'a': 'atoms', 'atom': 'atoms', 'e': 'energies',
         'energy': 'energies'},
    )
    _config_flags = (
        {'occ_norm': str, 'precondition': bool, 'preoptimize_v0r': bool,
         'recalc_ref_t_matrices': bool, 't-leed-l_max': int,
         'use_symmetry': bool},
        {'l_max': 't-leed-l_max', 'lmax': 't-leed-l_max',
         'occ': 'occ_norm', 'occupation': 'occ_norm', 'precon': 'precondition',
         'preopt': 'preoptimize_v0r', 'recalc': 'recalc_ref_t_matrices',
         'symmetry': 'use_symmetry', 't_leed_lmax': 't-leed-l_max'},
    )
    _occ_norms = ('mirror', 'project')

    def interpret_vlj_algo(self, assignment):
        """Assign parameter VLJ_ALGO.

        Without a flag, set the algorithms to be used. With the name
        of an algorithm as a flag, set the settings of that algorithm.
        """
        param = 'VLJ_ALGO'
        if not assignment.flag:
            self._interpret_vlj_algo_algorithms(assignment)
            return
        self._ensure_single_flag_assignment(assignment, param)
        algo = assignment.flag.upper()
        try:
            types, aliases = self._algo_flags[algo]
        except KeyError:
            self.rpars.setHaltingLevel(1)
            raise ParameterUnknownFlagError(param, assignment.flag) from None
        values = self._parse_flag_value_pairs(param, assignment,
                                              types, aliases)
        if 'grad_damping' in values:
            _LOGGER.warning(
                f'{param} {algo}: grad_damping is deprecated and has no '
                'effect. It will be removed in a future version.'
                )
        self.settings['VLJ_ALGO'][algo].update(values)

    def interpret_vlj_batch(self, assignment):
        """Assign parameter VLJ_BATCH."""
        param = 'VLJ_BATCH'
        self._ensure_no_flags_assignment(assignment, param)
        values = self._parse_flag_value_pairs(param, assignment,
                                              *self._batch_flags)
        for flag, value in values.items():
            if value < -1 or not value:  # Positive, or -1 for all
                self.rpars.setHaltingLevel(1)
                raise ParameterRangeError(
                    param,
                    message=(f'Invalid value {value} for flag {flag!r}. '
                             'Use a positive integer, or -1 for no '
                             'batching.'),
                    )
        self.settings['VLJ_BATCH'].update(values)

    def interpret_vlj_config(self, assignment):
        """Assign parameter VLJ_CONFIG."""
        param = 'VLJ_CONFIG'
        self._ensure_no_flags_assignment(assignment, param)
        values = self._parse_flag_value_pairs(param, assignment,
                                              *self._config_flags)
        occ_norm = values.get('occ_norm', self._occ_norms[0])
        if occ_norm not in self._occ_norms:
            self.rpars.setHaltingLevel(1)
            raise ParameterValueError(
                param,
                message=(f'Invalid value {occ_norm!r} for flag '
                         "'occ_norm'. Valid values are "
                         + ', '.join(repr(v) for v in self._occ_norms)),
                )
        self.settings['VLJ_CONFIG'].update(values)

    def _interpret_vlj_algo_algorithms(self, assignment):
        """Set the algorithms to be used, in the order given."""
        param = 'VLJ_ALGO'
        algos = [a.strip().upper() for a in assignment.values_str.split(',')
                 if a.strip()]
        if not algos:
            self.rpars.setHaltingLevel(1)
            raise ParameterHasNoValueError(param)
        unknown = [a for a in algos if a not in self._algo_flags]
        if unknown:
            self.rpars.setHaltingLevel(1)
            raise ParameterValueError(
                param,
                message=(f'Unknown algorithm(s) {", ".join(unknown)}. Known '
                         'algorithms: ' + ', '.join(self._algo_flags)),
                )
        if len(algos) > MAX_ALGORITHMS:
            self.rpars.setHaltingLevel(1)
            raise ParameterNumberOfInputsError(
                param,
                message=(f'At most {MAX_ALGORITHMS} algorithms are allowed, '
                         f'found {len(algos)}.'),
                )
        self.settings['VLJ_ALGO']['algorithms'] = algos

    def _parse_bool(self, value):
        """Return a bool from a string `value`, or raise ValueError."""
        for bool_, synonyms in self.bool_synonyms.items():
            if value.lower() in synonyms:
                return bool_
        msg = f'Unrecognized boolean value: {value!r}'
        raise ValueError(msg)

    def _parse_flag_value_pairs(self, param, assignment, types, aliases):
        """Return a dict of values from comma-separated 'flag value' pairs.

        Parameters
        ----------
        param : str
            The name of the parameter, used in error messages.
        assignment : Assignment
            The assignment of the parameter.
        types : dict
            Keys are the flags accepted, values the types of their
            values (e.g., bool, int, float, str).
        aliases : dict
            Keys are alternative names of flags, values the flags.

        Returns
        -------
        values : dict
            The value of each flag given, keyed by its name (not alias).

        Raises
        ------
        ParameterNumberOfInputsError
            If a pair is not made of a flag and a value.
        ParameterUnknownFlagError
            If a flag is not known.
        ParameterValueError
            If a value cannot be converted to the type of its flag.
        """
        values = {}
        for pair in assignment.values_str.split(','):
            flag, value = self._get_flag_value_from_pair(param, pair)
            flag = aliases.get(flag, flag)
            try:
                type_ = types[flag]
            except KeyError:
                self.rpars.setHaltingLevel(2)
                raise ParameterUnknownFlagError(param, repr(flag)) from None
            convert = self._parse_bool if type_ is bool else type_
            try:
                values[flag] = convert(value)
            except ValueError as exc:
                self.rpars.setHaltingLevel(1)
                raise ParameterValueError(
                    param,
                    message=f'Value {value!r} is invalid for flag {flag!r}',
                    ) from exc
        return values
