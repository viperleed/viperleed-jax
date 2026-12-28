"""Module tensor_calculator."""

__authors__ = ('Alexandra M. Imre (@alexmiame)', 'Paul Haidegger (@Paulhai7)')
__created__ = '2024-05-03'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import copy
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import interpax
from interpax import CubicSpline
from viperleed.calc import LOGGER as logger
from viperleed.calc.files.iorfactor import (
    beamlist_to_array,
    prepare_rfactor_energy_ranges,
)
from viperleed.calc.lib import leedbase
from viperleed.calc.lib import dynamic_numerical_lib as dnl
from viperleed.calc.lib import spline_interpolation


from viperleed_jax import utils
from viperleed_jax.batching import Batching
from viperleed_jax.constants import BOHR, HARTREE
from viperleed_jax.dense_quantum_numbers import (
    vmapped_l_array_to_compressed_quantum_index,
)
from viperleed_jax.lib import math
from viperleed_jax.lib.calculator import map_indices
from viperleed_jax.lib.derived_quantities.normalized_occupations import (
    NormalizedOccupations,
)
from viperleed_jax.lib.derived_quantities.onset_height_change import (
    OnsetHeightChange,
)
from viperleed_jax.lib.derived_quantities.propagtor import Propagators
from viperleed_jax.lib.derived_quantities.t_matrix import TMatrix
from viperleed_jax.lib.tensor_leed.t_matrix import vib_dependent_tmatrix
from viperleed_jax.lib_intensity import (
    compute_wave_vectors,
    intensity_prefactors,
    sum_intensity,
)
from viperleed.calc.lib.rfactor.pendry import r_pendry
from viperleed.calc.lib.rfactor.selection import select_rfactor_by_name
from viperleed.calc.lib.rfactor.utils import average_beam_array


### SWAP NumPy and SciPy for JAX and Interpax ###

# swap out numpy for jax.numpy
dnl.xp = jnp
dnl.stop_gradient = jax.lax.stop_gradient
# swap bincount, vmap and segement_sum
dnl.bincount = jnp.bincount
dnl.vmap = jax.vmap
dnl.segment_sum = jax.ops.segment_sum
# swap out scipy spline for interpax spline
dnl.CubicSpline = partial(interpax.CubicSpline, check=False)
dnl.PPoly = interpax.PPoly

# JIT average_beam_array
average_beam_array = jax.jit(
    average_beam_array, static_argnames=['beam_correspondence']
)


class TensorLEEDCalculator:
    """Main class for calculating tensor LEED intensities and R-factors.

    Parameters
    ----------
    ref_data : ReferenceData
        The reference data for LEED calculations.
    phaseshifts : ndarray
        The phaseshifts for LEED calculations.
    slab : viperleed.calc.classes.slab.Slab
        The slab object representing the crystal structure.
    rparams : Rparams
        The parameters for LEED calculations.
    interpolation_step : float, optional
        The step size for interpolation, by default 0.5.
    interpolation_deg : int, optional
        The degree of interpolation, by default 3.
    bc_type : str, optional
        The boundary condition type for interpolation, by default 'not-a-knot'.
    """

    def __init__(
        self,
        ref_calc_params,
        ref_calc_result,
        phaseshifts,
        slab,
        rparams,
        interpolation_step=0.5,
        interpolation_deg=None,
        recalculate_ref_t_matrices=None,
        bc_type='not-a-knot',
    ):
        self.ref_calc_params = ref_calc_params
        self.ref_calc_result = ref_calc_result
        self.phaseshifts = phaseshifts

        if recalculate_ref_t_matrices is None:
            self.recalculate_ref_t_matrices = rparams.VLJ_CONFIG[
                'recalc_ref_t_matrices'
            ]
        else:
            logger.debug(
                'Overriding recalculate_ref_t_matrices to '
                f'{recalculate_ref_t_matrices}'
            )
            self.recalculate_ref_t_matrices = recalculate_ref_t_matrices

        self.interpolation_deg = rparams.INTPOL_DEG
        if interpolation_deg is not None:
            logger.debug(
                f'Overriding interpolation degree to {interpolation_deg}'
            )
            self.interpolation_deg = interpolation_deg
        self.bc_type = bc_type
        self.use_symmetry = rparams.VLJ_CONFIG['use_symmetry']

        # get beam correspondence
        # note that beams with no experimental correspondence are assigned -1
        # this is handled in average_beam_array()
        # Note also that the first call of getBeamCorrespondence removes
        # experimental beams that have no theoretical counterpart.
        # It is therefore important that this is called before loading the
        # experimental beams below.
        beam_correspondence = leedbase.getBeamCorrespondence(slab, rparams)
        self.beam_correspondence = tuple(beam_correspondence)
        logger.debug(f'Beam correspondence: {self.beam_correspondence}')

        # get experimental intensities and hk
        if not rparams.expbeams:
            msg = (
                'No (pseudo)experimental beams loaded. This is required '
                'for the structure optimization.'
            )
            logger.error(msg)

        exp_energies, _, _, exp_intensities = beamlist_to_array(
            rparams.expbeams
        )

        # beam indices
        self.beam_indices = jnp.array([beam.hk for beam in rparams.ivbeams])
        self.n_beams = self.beam_indices.shape[0]

        self.comp_intensities = None
        self.comp_energies = None
        self.interpolation_step = interpolation_step
        self._parameter_space = None

        self.target_grid = jnp.arange(
            rparams.THEO_ENERGIES.start,
            rparams.THEO_ENERGIES.stop,
            self.interpolation_step,
        )

        # get V0r shift steps
        _rparams_copy = copy.deepcopy(rparams)
        _, _, iv_shift_range, _ = prepare_rfactor_energy_ranges(_rparams_copy)
        self._v0r_shift_steps = np.arange(
            iv_shift_range.start,
            iv_shift_range.stop + iv_shift_range.step,
            iv_shift_range.step,
        )

        # set up atom numbers
        self._atom_nums = np.array(
            [at.num for at in slab.atlist if not at.is_bulk]
        )

        # unit cell in Bohr radii
        self.unit_cell = slab.ab_cell.copy() / BOHR

        # theta and phi (in radians)
        self.theta = jnp.deg2rad(rparams.BEAM_INCIDENCE.theta)
        self.phi = jnp.deg2rad(rparams.BEAM_INCIDENCE.phi)

        # set l_max
        self.max_l_max = ref_calc_params.max_lmax

        # TODO: refactor into a dataclass
        self.energies = jnp.asarray(self.ref_calc_params.energies)

        self.origin_grid = ref_calc_params.incident_energy_ev

        self.delta_amp_prefactors = self._calc_delta_amp_prefactors()

        self._requested_batch_energies = rparams.VLJ_BATCH['energies']
        self._requested_batch_atoms = rparams.VLJ_BATCH['atoms']

        # default R-factor is Pendry
        self.rfactor_func = r_pendry

        if self.interpolation_deg != 3:
            msg = (
                'Only cubic interpolation (degree 3) is currently supported. '
                'This is a limitation of the underlying interpolation '
                'library.'
            )
            raise NotImplementedError(msg)

        # calculate batching
        self.batching = Batching(self.energies, ref_calc_params.lmax)

        self.set_experiment_intensity(exp_intensities, exp_energies)

        self.kappa = jnp.array(self.ref_calc_params.kappa)

        # evaluate the wave vectors
        self.wave_vectors = self._eval_wave_vectors()

    def _set_batch_sizes(self):
        """Set batch sizes for energies and atoms based on rparams."""
        # TODO: implement a memory-aware automatic batching
        batch_energies, batch_atoms = (
            self._requested_batch_energies,
            self._requested_batch_atoms,
        )
        if batch_atoms == -1:
            batch_atoms = len(self.parameter_space.atom_basis.scatterers)
        self.batch_atoms = batch_atoms

        if batch_energies == -1:
            batch_energies = self.energies.shape[0]
        self.batch_energies = batch_energies

        logger.debug(
            f'Using batch sizes: {self.batch_energies} energies, '
            f'{self.batch_atoms} atoms.'
        )

    @property
    def unit_cell_area(self):
        """Area of the surface unit cell in square Bohr radii."""
        # Add z = 0, as jnp.cross needs 3D vectors since JAX 0.12
        unit_cell_3d = jnp.pad(self.unit_cell, ((0, 1), (0, 0)))
        return jnp.linalg.norm(
            jnp.cross(unit_cell_3d[:, 0], unit_cell_3d[:, 1])
        )

    @property
    def reciprocal_unit_cell(self):
        """Reciprocal unit cell in inverse Bohr radii, one vector per row."""
        return 2 * jnp.pi * jnp.linalg.inv(self.unit_cell)

    def check_parameter_space_set(self):
        """Check whether the parameter space has been set.

        Raises
        ------
            ValueError: If the parameter space is not set.
        """
        if self._parameter_space is None:
            raise ValueError('Parameter space not set.')

    @property
    def parameter_space(self):
        """Return the parameter space."""
        self.check_parameter_space_set()
        return self._parameter_space

    def split_free_params(self, free_params):
        """Split free parameters into (V0r, geo, vib, occ) parameters."""
        self.check_parameter_space_set()
        return self._split_free_params(free_params)

    @property
    def n_free_parameters(self):
        """Number of free parameters of the parameter space."""
        return self.parameter_space.n_free_params

    @property
    def atom_ids(self):
        """Atom number of each scatterer in the parameter space."""
        self.check_parameter_space_set()
        return self._atom_ids

    @property
    def scatterer_to_atom_map(self):
        """Map scatterer IDs to atom IDs."""
        # TODO: move to parameter space or AtomBasis
        self.check_parameter_space_set()
        return map_indices(self.atom_ids, self._atom_nums)

    @property
    def n_atoms(self):
        """Return the number of atoms in the parameter space.

        This is (usually) different from the number of scatterers!
        """
        return np.unique(np.array(self.atom_ids)).size

    def set_rfactor(self, rfactor_name):
        """Select the R-factor function by its name."""
        self.rfactor_func = select_rfactor_by_name(rfactor_name)

    def set_experiment_intensity(self, comp_intensities, comp_energies):
        """Set the intensities to which calculated ones are compared.

        Also interpolates the intensities and their first two derivatives on
        the target grid, for use in the R-factor evaluation.

        Parameters
        ----------
        comp_intensities : array, shape (n_energies, n_beams)
            The (pseudo)experimental intensities.
        comp_energies : array, shape (n_energies,)
            The energies of `comp_intensities` in eV.
        """
        logger.debug(
            'Setting experimental intensities and initializing interpolators.'
        )

        self.comp_energies = jnp.asarray(comp_energies)
        self.comp_intensities = jnp.asarray(comp_intensities)
        # create spline for derivatives and inspection
        self.exp_spline = spline_interpolation.interpolate_ragged_array(
            comp_energies,
            comp_intensities,
            bc_type=self.bc_type,
        )
        exp_d1 = self.exp_spline.derivative()
        exp_d2 = exp_d1.derivative()
        # pre-calculate on target_grid for R-factor evaluation
        grid = np.asarray(self.target_grid)
        self._exp_data_on_target_grid = (
            jnp.asarray(self.exp_spline(grid)),
            jnp.asarray(exp_d1(grid)),
            jnp.asarray(exp_d2(grid)),
        )

    def set_parameter_space(self, parameter_space):
        """Set the parameter space and everything that depends on it.

        This determines the batch sizes and reference t-matrices, and
        pre-calculates all static t-matrices and propagators. An existing
        parameter space is replaced.

        Parameters
        ----------
        parameter_space : ParameterSpace
            The parameter space, with displacements already applied.
        """
        if self._parameter_space is not None:
            logger.debug('Overwriting parameter space.')
        # take delta_slab and set the parameter space
        self._parameter_space = parameter_space

        # set the atom IDs from the parameter space
        self._atom_ids = self.parameter_space.atom_basis.atom_ids

        # determine and set batch sizes
        # (needs to be done here, since we need atom info from parameter space)
        self._set_batch_sizes()

        if self.recalculate_ref_t_matrices:
            # calculate reference t-matrices for full LMAX
            logger.debug(
                f'Calculating {len(parameter_space.atom_basis)} reference '
                f't-matrices for LMAX={self.max_l_max}.'
            )
            ref_t_matrices = self._calculate_reference_t_matrices()
        else:
            # use the stored reference t-matrices from reference calculation
            ref_t_matrices = self.ref_calc_result.t_matrices
        # convert to jnp array
        self.ref_t_matrices = jnp.asarray(ref_t_matrices)

        # set up the derived quantities
        self._setup_derived_quantities()

        # set split free parameters function
        self._split_free_params = jax.jit(
            self.parameter_space.split_free_params()
        )
        # v0r transformer - could be made into a derived quantity
        self._v0r_transformer = jax.jit(self.parameter_space.v0r_transformer())

        logger.info('Calculator initialized with parameter space.')
        logger.debug(
            'This parameter space requires dynamic calculation of '
            f'{self.calc_t_matrices.n_dynamic_t_matrices} t-matrix(-ces) and '
            f'{self.calc_propagators.n_dynamic_values} propagator(s).'
        )

        logger.info(
            '\nParameter space set\n-----------------------\n'
            f'{self.parameter_space.info}'
        )

    def _setup_derived_quantities(self):
        """Set up derived quantities for the calculator."""
        self.check_parameter_space_set()

        # onset height of the inner potential
        self.calc_onset_height_change = OnsetHeightChange(self.parameter_space)

        # normalized occupations (i.e. chemical weights)
        self.calc_normalized_occupations = NormalizedOccupations(
            self.parameter_space,
        )

        # atomic t-matrices (will calculate static t-matrices during init)
        self.calc_t_matrices = TMatrix(
            self.parameter_space,
            self.energies,
            self.phaseshifts,
            self.batch_energies,
            self.max_l_max,
        )

        # propagators (will calculate static propagators during init)
        self.calc_propagators = Propagators(
            self.parameter_space,
            self.kappa,
            self.energies,
            self.batch_energies,
            self.batch_atoms,
            self.max_l_max,
            use_symmetry=self.use_symmetry,
        )

    def _calculate_reference_t_matrices(self):
        """Return the t-matrices of the reference calculation.

        Returns
        -------
        array, shape (n_energies, n_atoms, l_max + 1)
            The same quantity as the t-matrices stored in the tensors,
            i.e., averaged over the elements of each atom.
        """
        ref_t_matrices = []
        occupations = []
        for scatterer in self.parameter_space.atom_basis:
            # A previous search block changes the site, but not the tensors
            site = scatterer.atom.site
            ref_site = site if site.oriState is None else site.oriState
            vib_amp = ref_site.vibamp[scatterer.element]
            occupations.append(ref_site.occ[scatterer.element])
            batched_t_matrix = jax.vmap(
                vib_dependent_tmatrix, in_axes=(None, 0, 0, None)
            )
            ref_t_matrices.append(
                batched_t_matrix(
                    self.max_l_max,
                    self.phaseshifts[scatterer.site_element][:, : self.max_l_max + 1],
                    self.energies,
                    vib_amp,
                )
            )
        # The occupations of an atom add up to less than one if there are
        # vacancies, which do not scatter.
        averaged_t_matrices = average_perturbed_t_matrices(
            jnp.array(ref_t_matrices),
            self.scatterer_to_atom_map,
            jnp.array(occupations),
            self.n_atoms,
        )
        return jnp.einsum('ael->eal', averaged_t_matrices)

    def _calc_delta_amp_prefactors(self):
        energies = self.energies
        v_imag = self.ref_calc_params.v0i

        # energy dependent quantities
        out_k_par2 = self.ref_calc_params.kx_in
        out_k_par3 = self.ref_calc_params.ky_in

        k_inside = jnp.sqrt(2 * energies - 2j * v_imag + 1j * math.EPS)

        # Propagator evaluated relative to the muffin tin zero i.e.
        # it uses energy = incident electron energy + inner potential
        out_k_par = out_k_par2**2 + out_k_par3**2
        out_k_perp_inside = jnp.sqrt(
            ((2 * energies - 2j * v_imag)[:, jnp.newaxis] - out_k_par)
            + 1j * math.EPS
        )

        # Prefactors from Equation (41) from Rous, Pendry 1989
        return jnp.einsum(
            'e,eb,->eb',
            1 / k_inside,
            1 / out_k_perp_inside,
            1 / (2 * (self.unit_cell_area)),
        )

    def _eval_wave_vectors(self):
        return compute_wave_vectors(
            self.ref_calc_params,
            self.theta,
            self.phi,
            self.reciprocal_unit_cell,
            self.beam_indices,
        )

    def expand_params(self, free_params):
        """Return V0r shift, displacements, vib. amplitudes and occupations.

        The displacements (in Angstrom, one row per scatterer) are in LEED
        coordinates: (z, x, y), with positive z into the bulk. This is the
        opposite sign of z compared to POSCAR and DISPLACEMENTS.
        """
        _free_params = np.asarray(free_params)
        v0r_params, geo_params, vib_params, occ_params = self.split_free_params(
            _free_params
        )
        v0r_shift = self.parameter_space.v0r_transformer()(v0r_params)
        vib_amps = self.parameter_space.vib_tree(vib_params)
        displacements = self.parameter_space.geo_tree(geo_params)
        occupations = self.calc_normalized_occupations(occ_params)
        return v0r_shift, displacements, vib_amps, occupations

    def delta_amplitude(self, free_params):
        """Calculate the delta amplitude for a given set of free parameters.

        Note on chemical weights
        ------------------------
        The effect of chemical perturbations (i.e. substitutions) is calculated
        by simply multiplying the t-matrix with the (always positive) occupation
        weights in the calculate_delta_t_matrix() function.
        This seems weird at first glance, as one may expect that species species
        that have decreased occupations in respect to the reference
        calculation should have their contributions subtracted.
        However, this is not the case in the mixed t-matrix formalism, and is
        shown e.g. in the TensErLEED paper by Blum and Heinz eqs. (28-31).
        """
        self.check_parameter_space_set()
        _free_params = jnp.asarray(free_params)
        # split free parameters
        (_, geo_params, vib_params, occ_params) = self._split_free_params(
            _free_params
        )

        # chemical weights
        chem_weights = self.calc_normalized_occupations(occ_params)

        # Loop over batches
        # -----------------

        # Use python for loop here, as batches can have different array sizes

        batched_delta_amps = []
        for batch in self.batching.batches:
            l_max = batch.l_max
            energy_ids = jnp.asarray(batch.energy_indices)

            # propagators - already rotated
            propagators = self.calc_propagators(
                geo_params,
                energy_ids,
            )

            # crop propagators
            propagators = propagators[
                :, :, : (l_max + 1) ** 2, : (l_max + 1) ** 2
            ]

            # # dynamic t-matrices
            t_matrices = self.calc_t_matrices(
                vib_params,
                l_max,
                energy_ids,
            )

            # crop t-matrices
            ref_t_matrices = self.ref_t_matrices[energy_ids, :, : l_max + 1]
            t_matrices = t_matrices[:, :, : l_max + 1]

            # map t-matrices to compressed quantum index
            mapped_t_matrix_vib = vmapped_l_array_to_compressed_quantum_index(
                t_matrices, l_max
            )
            mapped_t_matrix_ref = vmapped_l_array_to_compressed_quantum_index(
                ref_t_matrices, l_max
            )

            energy_ids = jnp.arange(len(batch))  # smaller batch of energies
            l_delta_amps = batch_delta_amps(
                energy_ids,
                propagators,
                mapped_t_matrix_vib,
                mapped_t_matrix_ref,
                self.ref_calc_result.in_amps,
                self.ref_calc_result.out_amps,
                chem_weights,
                self.scatterer_to_atom_map,
                self.batch_atoms,
            )
            batched_delta_amps.append(l_delta_amps)

        # perform final processing and return
        return _recombine_delta_amps(
            batched_delta_amps,
            self.batching.restore_sorting,
            self.delta_amp_prefactors,
        )

    def intensity(self, free_params):
        """Return the beam intensities for a set of free parameters.

        Parameters
        ----------
        free_params : array, shape (n_free_parameters,)
            The normalized free parameters.

        Returns
        -------
        array, shape (n_energies, n_beams)
            The intensities at the energies of the reference calculation.
        """
        _free_params = jnp.asarray(free_params)
        delta_amplitude = self.delta_amplitude(_free_params)
        _, geo_params, _, _ = self._split_free_params(_free_params)
        prefactors = intensity_prefactors(
            self.calc_onset_height_change(geo_params),
            self.n_beams,
            self.theta,
            self.wave_vectors,
        )

        return sum_intensity(
            prefactors, self.ref_calc_result.ref_amps, delta_amplitude
        )

    @property
    def reference_intensity(self):
        """Beam intensities of the unperturbed reference structure."""
        dummy_delta_amps = jnp.zeros(
            (
                len(self.energies),
                self.n_beams,
            ),
            dtype=jnp.complex128,
        )

        prefactors = intensity_prefactors(
            jnp.array([0.0]),
            self.n_beams,
            self.theta,
            self.wave_vectors,
        )
        return sum_intensity(
            prefactors,
            self.ref_calc_result.ref_amps,
            dummy_delta_amps,
        )

    @property
    def unperturbed_intensity(self):
        """Return intensity from reference data without pertubation."""
        raise NotImplementedError

    def interpolated(self, free_params, deriv_deg=0):
        """Return interpolated intensity and energy derivatives."""
        return _interpolate_intensity(
            self.intensity(free_params),
            self.origin_grid,
            self.target_grid,
            deriv_deg,
            self.bc_type,
        )

    def R(self, free_params, groups=None, **kwargs):
        """Evaluate R-factor."""
        if self.comp_intensities is None:
            raise ValueError('Comparison intensity not set.')
        _free_params = jnp.asarray(free_params)

        v0r_param, *_ = self._split_free_params(_free_params)
        v0r_shift = self._v0r_transformer(v0r_param)

        # calculate the non-interpolated intensity
        non_interpolated_intensity = self.intensity(_free_params)

        # average the intensities according to the beam correspondence
        non_interpolated_intensity = average_beam_array(
            non_interpolated_intensity, self.beam_correspondence
        )

        v0i_electron_volt = -self.ref_calc_params.v0i * HARTREE

        return calc_r_factor(
            non_interpolated_intensity,
            v0r_shift,
            v0i_electron_volt,
            self.rfactor_func,
            self.origin_grid,
            self.interpolation_step,
            self.target_grid,
            self._exp_data_on_target_grid,
            groups=groups,
            **kwargs,
        )

    def R_val_and_grad(self, free_params):
        """Evaluate R-factor and its gradients."""
        val, grad = jax.value_and_grad(self.R)(free_params)
        grad = jnp.asarray(grad)
        return val, grad

    def grad_R(self, free_params):
        """Evaluate R-factor gradients."""
        _, grad = self.R_val_and_grad(free_params)
        return grad

    def benchmark(
        self, free_params=None, n_repeats=10, csv_file_path=None, use_grad=True
    ):
        """Run benchmarks and add log results."""
        logger.info('Runnning timing benchmarks for tensor-LEED calculation...')
        bench_results = utils.benchmark_calculator(
            self, free_params, n_repeats, csv_file_path, use_grad
        )
        logger.info(utils.format_benchmark_results(bench_results) + '\n')

    def apply_to_slab(self, slab, rpars, free_params):
        """Write the structure for `free_params` to `slab`.

        Sites and positions hold averages over elements and atoms. The
        differences from the averages go to the offsets of each atom, as
        for a TensErLEED search. They replace the previous offsets, which
        are part of the structure.
        """
        # make sure free_params do not exceed bounds
        np.clip(free_params, 0.0, 1.0, out=free_params)
        # atom basis from parameter space
        atom_basis = self.parameter_space.atom_basis
        for atom in slab:
            atom.storeOriState()
            # displacements are relative to the reference calculation
            atom.pos = atom.oriState.pos.copy()
        for site in slab.sitelist:
            if site.oriState is None:
                tmp = copy.deepcopy(site)
                site.oriState = tmp

        # update geometries just in case
        slab.collapse_fractional_coordinates()
        slab.update_cartesian_from_fractional()
        slab.update_layer_coordinates()

        # expand the reduced parameter vector
        v0r, displacements, vibrations, occupations = self.expand_params(
            free_params
        )

        # update V0r in rpars, which needs a number, not an array
        rpars.best_v0r = float(v0r[0])

        # convert to numpy arrays
        v0r = np.array(v0r)
        displacements = np.array(displacements)
        # convert displacements from zxy to xyz order; the sign of z stays,
        # as cartpos also has positive z into the bulk
        displacements = displacements[:, [1, 2, 0]]
        vibrations = np.array(vibrations)
        occupations = np.array(occupations)

        for at in slab.atlist:
            if at.is_bulk:
                continue
            at_scatterers = [
                s for s in atom_basis.scatterers if s.num == at.num
            ]
            scatterer_indices = [
                atom_basis.scatterers.index(s) for s in at_scatterers
            ]
            scatterer_indices = np.array(scatterer_indices)

            at_displacements = displacements[scatterer_indices]
            at_occupations = occupations[scatterer_indices]

            averaged_displacement = _weighted_average(
                at_displacements, at_occupations
            )

            rel_at_displacements = at_displacements - averaged_displacement

            at.cartpos += averaged_displacement

            for scatterer, rel_disp in zip(at_scatterers, rel_at_displacements):
                at.offset_geo[scatterer.element] = rel_disp

        slab.update_fractional_from_cartesian()

        for site in slab.sitelist:
            for element in site.vibamp:
                siteel_scatterers = [
                    s
                    for s in atom_basis.scatterers
                    if s.site == site.label and s.element == element
                ]
                if len(siteel_scatterers) == 0:
                    continue

                scatterer_indices = [
                    atom_basis.scatterers.index(s) for s in siteel_scatterers
                ]
                scatterer_indices = np.array(scatterer_indices)

                scatterer_vibs = vibrations[scatterer_indices]
                scatterer_occupations = occupations[scatterer_indices]

                averaged_vib = _weighted_average(
                    scatterer_vibs, scatterer_occupations
                )
                averaged_occ = scatterer_occupations.sum() / len(
                    scatterer_occupations
                )

                rel_scatterer_vibs = scatterer_vibs - averaged_vib
                rel_scatterer_occ = scatterer_occupations - averaged_occ

                site.vibamp[element] = averaged_vib
                site.occ[element] = averaged_occ

                for scatterer, rel_vib, rel_occ in zip(
                    siteel_scatterers, rel_scatterer_vibs, rel_scatterer_occ
                ):
                    scatterer.atom.offset_vib[element] = rel_vib
                    scatterer.atom.offset_occ[element] = rel_occ


def _weighted_average(values, weights):
    """Average over the first axis, with equal weights if all are zero."""
    if not weights.any():
        return values.mean(axis=0)
    return (values.T * weights).T.sum(axis=0) / weights.sum()


def evaluate_perturbed_t_matrix(propagator, vib_t_matrix):
    """Evaluate the perturbed t-matrix for a given propagator and vibrational t-matrix."""
    # Equation (33) in Rous, Pendry 1989
    perturbed_t_matrix = jnp.dot(
        propagator.T * (1j * vib_t_matrix), propagator.T
    )
    return perturbed_t_matrix


def average_perturbed_t_matrices(
    perturbed_t_matrices, scatterer_to_atom_map, chem_weights, n_atoms
):
    """Average the perturbed t-matrices over the atom basis."""
    _scatterer_to_atom_map = np.asarray(scatterer_to_atom_map)
    n_atom_basis = _scatterer_to_atom_map.size
    if n_atom_basis != chem_weights.size:
        raise ValueError('atom_ids and chem_weights must have the same size.')
    elif perturbed_t_matrices.shape[0] != n_atom_basis:
        raise ValueError(
            'perturbed_t_matrices must have the same number of rows as atom_ids.'
        )
    # multiply each perturbed t-matrix with the corresponding chemical weight
    weighted_t_matrices = (
        perturbed_t_matrices * chem_weights[:, jnp.newaxis, jnp.newaxis]
    )
    # sum over the atom basis
    averaged_t_matrix = jax.ops.segment_sum(
        data=weighted_t_matrices,
        segment_ids=_scatterer_to_atom_map,
        num_segments=n_atoms,
    )
    return averaged_t_matrix


def evaluate_delta_t_matrix(averaged_t_matrix, t_matrix_ref):
    """Evaluate the delta t-matrix."""
    # Equation (33) in Rous, Pendry 1989
    delta_t_matrix = averaged_t_matrix - jnp.diag(1j * t_matrix_ref)
    return delta_t_matrix


@partial(jax.jit, static_argnames=['batch_atoms', 'scatterer_to_atom_map'])
def batch_delta_amps(
    energy_ids,
    propagators,
    t_matrix_vib,
    t_matrix_ref,
    amps_in,
    amps_out,
    chem_weights,
    scatterer_to_atom_map,
    batch_atoms,
):
    """Calculate delta amplitudes, without prefactors, for some energies.

    Below, n_lm is (l_max + 1)**2, the size of the dense (l, m) index.

    Parameters
    ----------
    energy_ids : array, shape (n_ids,)
        Indices along the first (energy) axis of the arrays below.
    propagators : array, shape (n_energies, n_scatterers, n_lm, n_lm)
        Propagators for the displacement of each scatterer.
    t_matrix_vib : array, shape (n_energies, n_scatterers, n_lm)
        Vibration-dependent t-matrices of the scatterers.
    t_matrix_ref : array, shape (n_energies, n_atoms, n_lm)
        The t-matrices of the reference calculation.
    amps_in : array, shape (n_energies, n_atoms, n_lm)
        Tensor amplitudes of the incident beam.
    amps_out : array, shape (n_energies, n_atoms, n_beams, n_lm)
        Tensor amplitudes of the outgoing beams.
    chem_weights : array, shape (n_scatterers,)
        Occupation of each scatterer.
    scatterer_to_atom_map : tuple of int
        For each scatterer, the index of its atom. Several scatterers can
        share one atom. Compiled as static argument.
    batch_atoms : int
        Number of scatterers or atoms to process at once. Compiled as
        static argument.

    Returns
    -------
    array, shape (n_ids, n_beams)
        The delta amplitudes, summed over all atoms.
    """
    # the number of scatterers != number of atoms (shared occupations)
    n_scatterers = t_matrix_vib.shape[1]
    n_atoms = t_matrix_ref.shape[1]

    # @jax.checkpoint
    def calc_energy(e_id):
        def compute_perturbed_t_matrices(a):
            # get the propagator for the current atom
            propagator = propagators[e_id, a].conj()
            # get the vibrational t-matrix for the current atom
            t_matrix_vib_a = t_matrix_vib[e_id, a]
            # calculate the perturbed t-matrix
            return evaluate_perturbed_t_matrix(propagator, t_matrix_vib_a)

        perturbed_t_matrices = jax.lax.map(
            compute_perturbed_t_matrices,
            jnp.arange(n_scatterers),
            batch_size=batch_atoms,
        )

        # average the perturbed t-matrices over the atom basis
        averaged_t_matrix = average_perturbed_t_matrices(
            perturbed_t_matrices,
            scatterer_to_atom_map,
            chem_weights,
            n_atoms,
        )

        def compute_delta_t_matrix(a):
            # get the perturbed t-matrix for the current atom
            perturbed_t_matrix = averaged_t_matrix[a]
            # get the reference t-matrix for the current atom
            t_matrix_ref_a = t_matrix_ref[e_id, a]
            # calculate the delta t-matrix
            return evaluate_delta_t_matrix(perturbed_t_matrix, t_matrix_ref_a)

        delta_t_matrix = jax.lax.map(
            compute_delta_t_matrix,
            jnp.arange(n_atoms),
            batch_size=batch_atoms,
        )

        def compute_atom_contrib(a):
            # get the propagator for the current atom, index a
            return jnp.einsum(
                'bl,lk,k->b',
                amps_out[e_id, a],
                delta_t_matrix[a],
                amps_in[e_id, a],
                optimize='optimal',
            )

        # calculate and sum up the contributions from all atoms
        beam_contribs = jax.lax.map(
            compute_atom_contrib,
            jnp.arange(n_atoms),
            batch_size=batch_atoms,
        )
        return jnp.sum(beam_contribs, axis=0)

    # batch over energies?
    return jax.lax.map(calc_energy, energy_ids)


@partial(
    jax.jit,
    static_argnames=(
        'interpolation_step',
        'rfactor_func',
        'groups',
        'num_groups',
    ),
)
def calc_r_factor(
    non_interpolated_intensity,
    v0r_shift,
    v0i_electron_volt,
    rfactor_func,
    origin_grid,
    interpolation_step,
    target_grid,
    exp_data_on_target_grid,
    groups=None,
    num_groups=None,
    **kwargs,
):
    """Calculate the R factor between calculated and experimental beams.

    Parameters
    ----------
    non_interpolated_intensity : array, shape (n_energies, n_beams)
        Calculated intensities on `origin_grid`, averaged according to
        the beam correspondence.
    v0r_shift : array
        Shift of the real part of the inner potential in eV. Added to the
        energies of the calculated intensities.
    v0i_electron_volt : float
        Imaginary part of the inner potential in eV.
    rfactor_func : callable
        The R-factor function. Compiled as static argument.
    origin_grid : array, shape (n_energies,)
        Energies of the calculated intensities in eV.
    interpolation_step : float
        Step of `target_grid` in eV. Compiled as static argument.
    target_grid : array
        Energies in eV at which the beams are compared.
    exp_data_on_target_grid : tuple of array
        Experimental intensities and their first and second derivatives
        on `target_grid`.
    groups, num_groups : optional
        Passed on to `rfactor_func`. Compiled as static arguments.
    **kwargs
        Additional keyword arguments for `rfactor_func`.

    Returns
    -------
    array
        The result of `rfactor_func`.
    """
    # Build JAX-compatible splines inside jit;
    # the_shift MUST be 0.0 here to guarantee matching energies, so construct
    #  the theo splines on an already shifted grid
    theo_spline = CubicSpline(
        origin_grid + v0r_shift,    # v0r_shift included here
        non_interpolated_intensity,
        check=False,
        extrapolate=False,
    )

    return rfactor_func(
        v0i_electron_volt,
        interpolation_step,
        target_grid,
        data_and_derivatives_1=exp_data_on_target_grid,
        data_spline_2=theo_spline,
        groups=groups,
        num_groups=num_groups,
        shift_2nd_spline=0.0,
        **kwargs,
    )


@jax.jit
def _recombine_delta_amps(energy_batched, sorting_order, prefactors):
    # combine to one array
    delta_amps = jnp.concatenate(energy_batched, axis=0)
    # re-sort to the original order
    delta_amps = delta_amps[sorting_order]
    # apply prefactors and return
    return delta_amps * prefactors


@partial(jax.jit, static_argnames=['deriv_deg', 'bc_type'])
def _interpolate_intensity(
    intensity,
    origin_grid,
    target_grid,
    deriv_deg,
    bc_type,
):
    spline = CubicSpline(
        origin_grid,
        intensity,
        bc_type=bc_type,
        extrapolate=False,
        check=False,  # TODO: do check once in the object creation
    )
    for _ in range(deriv_deg):
        spline = spline.derivative()
    return spline(target_grid)
