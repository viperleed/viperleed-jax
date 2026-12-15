"""Module backend of viperleed_jax.plugin.

Defines JaxSearch, the search backend of viperleed.calc provided by
viperleed-jax. Select it with BACKEND search = viperleed-jax (or one of
its alternative names jax, viperleed_jax, vlj) in PARAMETERS. It is
registered as entry point 'calc.backend.search.viperleed-jax' in group
'viperleed.plugins'. Importing this module does not import JAX.
"""

__authors__ = (
    'Alexander M. Imre (@amimre)',
    'Michele Riva (@michele-riva)',
)
__created__ = '2026-12-08'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import logging
import multiprocessing as mp
from importlib.util import find_spec
from pathlib import Path

from viperleed.calc.backends.base import SearchBackend
from viperleed.calc.backends.errors import BackendCheckError
from viperleed.calc.lib.leedbase import getMaxTensorIndex

from viperleed_jax.plugin.parameters import PLUGIN_NAME

_LOGGER = logging.getLogger(__name__)

# The ERROR-CALCULATION section, which cannot follow a jax search
_ERRORCALC_SECTION = 5

# The REFERENCE-CALCULATION section, which produces tensors
_REFCALC_SECTION = 1

# The SEARCH section
_SEARCH_SECTION = 3


class JaxSearch(SearchBackend):
    """A structure search with automatic differentiation in JAX.

    Amplitude changes are calculated on the fly from the tensors of
    a TensErLEED reference calculation: no delta amplitudes are needed
    (requires_deltas is False, so viperleed skips section 2). The
    search also calculates the R factor of the best structure, so
    viperleed does not run superpos and the R factor (sections 31 and
    12) after it. As superpos is not implemented on its own, sections
    31 and 12 cannot be requested without a search before them.
    viperleed-jax has no error calculation: the core one cannot
    follow a jax search in the same run (see check).
    Each call to run optimizes the block of DISPLACEMENTS selected by
    viperleed, which moves on to the next blocks and repeats loops, as
    for every search backend. Configure the search with parameters
    VLJ_ALGO, VLJ_BATCH, and VLJ_CONFIG.
    """

    aliases = ('jax', 'viperleed_jax', 'vlj')
    includes_superpos_and_rfactor = True
    name = PLUGIN_NAME
    requires_deltas = False
    supp_files = (
        '*_history.npz',
        'POSCAR_*_intermediate',
        'VIBROCC_*_intermediate',
        'parameter_space_*.pdf',
    )
    supports_domains = False

    # Python packages needed to run, other than viperleed. Checked
    # without importing them, as importing JAX is slow.
    _dependencies = (
        'anytree',
        'clinamen2',
        'equinox',
        'interpax',
        'jax',
        'spbessax',
        'tqdm',
    )

    def check(self, rpars):
        """Raise BackendCheckError if the jax search cannot run.

        The method also selects the 'spawn' start method for
        multiprocessing, unless one was selected already: forking a
        process after JAX has started its threads may deadlock.

        Parameters
        ----------
        rpars : Rparams
            The parameters of the calculation.

        Raises
        ------
        BackendCheckError
            If some of the dependencies are not installed, if there
            are no tensors and no reference calculation will produce
            them, if the DISPLACEMENTS file cannot be read, or if an
            error calculation should run after the search.
        """
        self._check_no_errorcalc_after_search(rpars)
        self._check_dependencies()
        self._check_tensors(rpars)
        self._check_displacements()
        self._select_spawn_start_method(rpars)

    def numerical_library(self):
        """Return a context in which viperleed.calc uses JAX."""
        from viperleed_jax.numerical_library import use_jax  # noqa: PLC0415
        return use_jax()

    def run(self, slab, rpars):
        """Optimize the structure for the current DISPLACEMENTS block."""
        from viperleed_jax.plugin.search import run_search  # noqa: PLC0415
        run_search(slab, rpars)

    def _check_dependencies(self):
        """Raise BackendCheckError if a dependency is not installed."""
        missing = [m for m in self._dependencies if find_spec(m) is None]
        if missing:
            msg = (f'The {self.name} search backend needs Python packages '
                   + ', '.join(missing) + ', which are not installed. '
                   'Reinstall viperleed-jax.')
            raise BackendCheckError(msg)

    @staticmethod
    def _check_displacements():
        """Raise BackendCheckError if DISPLACEMENTS cannot be read.

        If there is no DISPLACEMENTS file (yet), viperleed complains
        when it runs the search.
        """
        # pylint: disable-next=import-outside-toplevel
        from viperleed_jax.plugin.search import (  # noqa: PLC0415
            DISPLACEMENTS_FILE,
            read_displacements,
        )
        if not Path(DISPLACEMENTS_FILE).is_file():
            return
        try:
            read_displacements(DISPLACEMENTS_FILE)
        except Exception as exc:  # Any problem with the file
            msg = (f'Cannot read {DISPLACEMENTS_FILE} for the {PLUGIN_NAME} '
                   f'search backend: {exc}')
            raise BackendCheckError(msg) from exc

    def _check_no_errorcalc_after_search(self, rpars):
        """Raise BackendCheckError if section 5 follows a search in RUN.

        The core error calculation of viperleed calculates its own
        TensErLEED delta amplitudes and superpos, independently of the
        search backend. However, it calculates R factors at the fixed
        inner-potential shift rpars.best_v0r, which must lie on the
        grid of IV_SHIFT_RANGE, as found by a TensErLEED R factor. The
        jax search optimizes the shift continuously instead. An error
        calculation in a separate run (without a search) starts from
        the R factor of the reference calculation, as usual.
        """
        run = rpars.RUN
        if _SEARCH_SECTION not in run or _ERRORCALC_SECTION not in run:
            return
        first_search = run.index(_SEARCH_SECTION)
        if _ERRORCALC_SECTION not in run[first_search:]:
            return
        msg = (f'The error calculation (section {_ERRORCALC_SECTION}) '
               f'cannot run after a {self.name} search in the same '
               'calculation: it needs the inner-potential shift from a '
               f'TensErLEED R factor, while the {self.name} search '
               'optimizes it continuously. Run the error calculation '
               f'separately, with RUN = {_ERRORCALC_SECTION}, after the '
               'search.')
        raise BackendCheckError(msg)

    def _check_tensors(self, rpars):
        """Raise BackendCheckError if no tensors will be available."""
        if _REFCALC_SECTION in rpars.RUN:
            return
        homes = [Path(), rpars.paths.home]
        if any(getMaxTensorIndex(h) for h in homes if h is not None):
            return
        msg = (f'The {self.name} search backend needs the tensors of a '
               'TensErLEED reference calculation, but none were found. Run '
               f'a reference calculation first (RUN = {_REFCALC_SECTION}).')
        raise BackendCheckError(msg)

    @staticmethod
    def _select_spawn_start_method(rpars):
        """Use the 'spawn' start method for multiprocessing, if possible."""
        method = mp.get_start_method(allow_none=True)
        if method is None:
            mp.set_start_method('spawn')
            return
        if method == 'spawn':
            return
        _LOGGER.warning(
            f'The {PLUGIN_NAME} search backend expects the multiprocessing '
            f'start method to be "spawn", but it is {method!r}. This may '
            'raise several warnings and lead to unexpected behavior. '
            'Consider setting the start method to "spawn" before running '
            'viperleed.calc.'
            )
        rpars.setHaltingLevel(1)
