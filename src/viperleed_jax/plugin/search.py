"""Module search of viperleed_jax.plugin.

The structure search run by the jax search backend of viperleed.calc.
It optimizes one block of the DISPLACEMENTS file at a time, the one
selected by viperleed.calc, which handles the sequence of search blocks
and loops as for any search backend. Ported from viperleed.calc.vlj.search
(viperleed's viperleed-jax-plugin branch).
"""

__authors__ = (
    'Alexander M. Imre (@amimre)',
    'Florian Kraushofer (@fkraushofer)',
    'Michele Riva (@michele-riva)',
)
__created__ = '2025-04-17'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import copy
import logging
import subprocess
from pathlib import Path

import numpy as np
from viperleed.calc.constants import DEFAULT_TENSORS
from viperleed.calc.files import poscar
from viperleed.calc.files.new_displacements.file import DisplacementsFile
from viperleed.calc.files.new_displacements.segments import SearchBlock
from viperleed.calc.files.vibrocc import writeVIBROCC
from viperleed.calc.sections.rfactor import determine_integer_or_fractional

_LOGGER = logging.getLogger(__name__)
DISPLACEMENTS_FILE = 'DISPLACEMENTS'


def find_tensors(rpars):
    """Return the path to the tensors of rpars.TENSOR_INDEX.

    The tensors are looked up, in this order, as an unpacked folder or
    as a zip archive in the Tensors folder of the current directory,
    then as a zip archive in the Tensors folder of rpars.paths.home.

    Parameters
    ----------
    rpars : Rparams
        The parameters of the calculation.

    Returns
    -------
    tensor_path : Path
        The path to the folder or archive with the tensors.

    Raises
    ------
    FileNotFoundError
        If no tensors are found.
    """
    tensor_dir_name = f'{DEFAULT_TENSORS}_{rpars.TENSOR_INDEX:03d}'
    tensor_zip_name = tensor_dir_name + '.zip'
    candidates = (
        Path(DEFAULT_TENSORS, tensor_dir_name),
        Path(DEFAULT_TENSORS, tensor_zip_name),
        rpars.paths.home / DEFAULT_TENSORS / tensor_zip_name,
    )
    for candidate, is_ok in zip(candidates, (Path.is_dir, Path.is_file,
                                             Path.is_file)):
        if is_ok(candidate):
            return candidate
    msg = f'{tensor_dir_name}(.zip) not found.'
    raise FileNotFoundError(msg)


def read_displacements(filename=DISPLACEMENTS_FILE):
    """Return a DisplacementsFile read from `filename`."""
    displacements = DisplacementsFile()
    displacements.read(filename)
    return displacements


def run_search(slab, rpars):
    """Optimize the structure for the current block of DISPLACEMENTS.

    viperleed.calc selects the block (rpars.search_index), and moves
    on to the next blocks and repeats loops after the search, as for
    every search backend. The optimization starts from the current
    structure of `slab`, i.e., from the result of the previous block,
    if any. The ranges of DISPLACEMENTS are relative to this start. The
    OFFSETS of DISPLACEMENTS are not applied here: viperleed.calc
    applies them to `slab`, once per calculation, for all backends.
    The result is never worse than the start (see OptimizerIterator).

    Parameters
    ----------
    slab : Slab
        The structure of the calculation. At the end, it holds the
        best structure found.
    rpars : Rparams
        The parameters of the calculation. At the end, rpars.last_R
        and rpars.stored_R['superpos'] hold the R factors of the best
        structure found.

    Returns
    -------
    None.

    Raises
    ------
    RuntimeError
        If viperleed.calc and the DISPLACEMENTS parser used by the
        jax search find a different number of search blocks.
    """
    displacements = read_displacements()
    search_block = _get_current_search_block(displacements, rpars)
    tensor_path = find_tensors(rpars)
    _optimize_block(slab, rpars, search_block, tensor_path)


def _export_parameter_space(parameter_space, label):
    """Try to export a tree view of `parameter_space` to a PDF file.

    Only failures of the external `dot` tool (missing, or exiting
    with an error) are logged as warnings. Any other error, such
    as a mismatch with the plugin's interface, is raised.
    """
    filename = f'parameter_space_{label}.pdf'
    try:
        parameter_space.graphical_export(filename, export_options=None)
    except (OSError, subprocess.CalledProcessError) as exc:
        _LOGGER.warning(
            f'Could not export parameter space tree view: {exc}. '
            'Dot language support may not be available. Graphical export '
            'is handled by the `dot` tool from the `graphviz` package. '
            'See https://www.graphviz.org for details.'
            )
    else:
        _LOGGER.info(f'Parameter space tree view exported to {filename}')


def _get_current_search_block(displacements, rpars):
    """Return the search block of `displacements` selected by viperleed.

    viperleed.calc reads DISPLACEMENTS with its own reader, and keeps
    track of the current block via rpars.search_index, an index into
    its rpars.disp_blocks. The search blocks of the new parser, in the
    order of the file, correspond to the same indices.
    """
    blocks = [b for b in displacements.descendants
              if isinstance(b, SearchBlock)]
    n_core_blocks = len(rpars.disp_blocks)
    if len(blocks) != n_core_blocks:
        msg = (f'The viperleed-jax search found {len(blocks)} search '
               f'block(s) in {DISPLACEMENTS_FILE}, but viperleed.calc found '
               f'{n_core_blocks}. This happens, e.g., with a bare xy or ab '
               'direction, which viperleed.calc splits into two blocks: '
               'give each direction explicitly (e.g., xy[1 0] and xy[0 1], '
               'in two search blocks).')
        raise RuntimeError(msg)
    search_block = blocks[rpars.search_index]
    _LOGGER.info(f'Optimizing search block {search_block.label!r} '
                 f'({rpars.search_index + 1} of {len(blocks)}).')
    return search_block


def _optimize_block(slab, rpars, search_block, tensor_path):
    """Optimize the structure for one search block of DISPLACEMENTS."""
    # Import the heavy parts only now
    # pylint: disable=import-outside-toplevel
    from viperleed_jax.from_objects import (  # noqa: PLC0415
        setup_tl_calculator,
        setup_tl_parameter_space,
    )
    from viperleed_jax.optimization.iterator import (  # noqa: PLC0415
        OptimizerIterator,
    )
    from viperleed_jax.utils import (  # noqa: PLC0415
        benchmark_calculator,
        format_benchmark_results,
    )

    # create the raw parameter space (without applying DISPLACEMENTS yet)
    parameter_space = setup_tl_parameter_space(slab, rpars)

    # apply the current search block (generates constraints and bounds)
    parameter_space.apply_search_segment(search_block)

    calculator = setup_tl_calculator(
        slab,
        rpars,
        tensor_path=tensor_path,
        phaseshifts_path=Path('PHASESHIFTS').resolve(),
    )
    calculator.set_parameter_space(parameter_space)
    _LOGGER.debug(str(parameter_space))
    calculator.set_rfactor(rpars.R_FACTOR_TYPE.name)
    _export_parameter_space(parameter_space, search_block.label)

    optimizer_iterator = OptimizerIterator(calculator=calculator, rpars=rpars)
    benchmark_results = benchmark_calculator(
        calculator, use_grad=optimizer_iterator.scheduled_gradients
    )
    _LOGGER.info(format_benchmark_results(benchmark_results))

    starting_x = optimizer_iterator.suggested_starting_point
    _LOGGER.debug(f'Initial parameter vector:\n{starting_x}')
    starting_r = calculator.R(starting_x)
    used_v0r, *_ = calculator.expand_params(starting_x)
    used_v0r = float(used_v0r[0])
    _LOGGER.info(
        f'R-factor for unperturbed structure: {starting_r:.4f} with inner '
        f'potential shift of {used_v0r:.2f} eV.'
        )

    # Keep the best result over all optimizers: a later optimizer
    # in the chain may end up worse than an earlier one. A NaN R
    # counts as the worst, as NaN compares False with anything.
    best_name, best_result, best_r = None, None, np.inf
    for optimizer_id, (optimizer, result) in enumerate(optimizer_iterator):
        _LOGGER.info(f'Optimizer {optimizer.name} finished with best '
                     f'R = {result.best_R:.4f}')
        _LOGGER.debug(f'Optimizer result:\n{result.best_x}')
        _write_intermediate_results(slab, rpars, calculator, result,
                                    f'TLOpt_{optimizer_id}_{optimizer.name}')
        r_factor = np.nan_to_num(result.best_R, nan=np.inf)
        if best_result is None or r_factor < best_r:
            best_name, best_result, best_r = optimizer.name, result, r_factor

    integer_fractional_mask = determine_integer_or_fractional(rpars)
    integer_fractional_r = calculator.R(
        best_result.best_x, groups=integer_fractional_mask, num_groups=2
    )
    rpars.stored_R['superpos'] = (
        best_result.best_R,
        integer_fractional_r[0],
        integer_fractional_r[1],
    )
    # The R factor of this block: used for loops of search blocks,
    # and by viperleed.calc after the search
    rpars.last_R = float(best_result.best_R)
    _LOGGER.info(
        f'Finished optimization with best R = {best_result.best_R:.4f} '
        f'({rpars.stored_R["superpos"][1]:.4f}, '
        f'{rpars.stored_R["superpos"][2]:.4f}) from optimizer {best_name}'
        )
    _LOGGER.debug(f'Best parameter vector:\n{best_result.best_x}')

    _LOGGER.debug('Applying final result to slab object.')
    calculator.apply_to_slab(slab, rpars, best_result.best_x)
    poscar.write(slab, 'POSCAR', comments='all')
    writeVIBROCC(slab, 'VIBROCC', silent=False)
    rpars.files_to_out.add('POSCAR')
    rpars.files_to_out.add('VIBROCC')


def _write_intermediate_results(slab, rpars, calculator, result, prefix):
    """Write the structure and the history of one optimizer to files."""
    tmp_slab = copy.deepcopy(slab)
    calculator.apply_to_slab(tmp_slab, rpars, result.best_x)
    poscar.write(tmp_slab, f'POSCAR_{prefix}_intermediate', comments='all')
    writeVIBROCC(tmp_slab, f'VIBROCC_{prefix}_intermediate', silent=True)
    result.write_to_file(f'{prefix}_history.npz')
