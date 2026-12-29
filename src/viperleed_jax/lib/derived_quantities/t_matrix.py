"""Module t-matrix."""

__authors__ = ('Alexandra M. Imre (@alexmiame)',)
__created__ = '2025-06-24'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'


from dataclasses import dataclass, field
from functools import partial

import jax
import numpy as np
from jax import numpy as jnp
from viperleed.calc import LOGGER as logger

from viperleed_jax import jax_config  # noqa: F401  # Configure JAX
from viperleed_jax.lib.tensor_leed.t_matrix import (
    calculate_t_matrices,
    vib_dependent_tmatrix,
)
from viperleed_jax.transformation_tree.derived_quantities import (
    LinearPropagatedQuantity,
)
from viperleed_jax.transformation_tree.linear_transformer import LinearMap


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        'energies',
        'static_t_matrices',
        't_matrix_id',
        'is_dynamic_mask',
    ],
    meta_fields=[
        'dynamic_site_elements',
    ],
)
@dataclass
class TMatrixContext:
    """Data that `calculate_t_matrices` needs besides the vibrations.

    Attributes
    ----------
    energies : array, shape (n_energies,)
        The energies in Hartree.
    static_t_matrices : array, shape (n_energies, n_static, l_max + 1)
        Pre-calculated static t-matrices. Empty if there are none.
    dynamic_site_elements : tuple of SiteEl
        The site-element of each dynamic t-matrix. Static for JAX.
    t_matrix_id : array of int, shape (n_scatterers,)
        For each scatterer, the index of its t-matrix among the dynamic or
        the static ones.
    is_dynamic_mask : array of bool, shape (n_scatterers,)
        For each scatterer, whether its t-matrix is dynamic.
    """

    energies: jnp.ndarray
    static_t_matrices: jnp.ndarray
    dynamic_site_elements: jnp.ndarray = field(metadata={'static': True})
    t_matrix_id: jnp.ndarray
    is_dynamic_mask: jnp.ndarray


class TMatrix(LinearPropagatedQuantity):
    """Vibration-dependent atomic t-matrices of all scatterers.

    The t-matrices of scatterers with fixed vibration amplitudes (static)
    are calculated once, during initialization. The others (dynamic) are
    calculated in each call. Scatterers with linked vibration amplitudes
    can share a t-matrix.

    Parameters
    ----------
    parameter_space : ParameterSpace
        The parameter space, with all trees finalized.
    energies : array, shape (n_energies,)
        The energies of the reference calculation in Hartree.
    phaseshifts : Phaseshifts
        The phaseshifts, interpolated to `energies`.
    batch_energies : int
        Number of energies to process at once.
    max_l_max : int
        Highest angular momentum quantum number.
    """

    def __init__(
        self,
        parameter_space,
        energies,
        phaseshifts,
        batch_energies,
        max_l_max,
    ):
        super().__init__(
            parameter_space, name='t-matrix', transformer_class=LinearMap
        )
        self.phaseshifts = phaseshifts
        self.batch_energies = batch_energies
        logger.debug(
            f'Pre-calculating {self.n_static_values} static t-matrix(-ces).'
        )
        static_t_matrices = self._calculate_static_t_matrices(
            energies, batch_energies, max_l_max
        )

        self.context = TMatrixContext(
            energies=energies,
            static_t_matrices=static_t_matrices,
            dynamic_site_elements=self.dynamic_t_matrix_site_elements,
            t_matrix_id=self.t_matrix_id.copy(),
            is_dynamic_mask=self.is_dynamic_t_matrix.copy(),
        )

    def _set_tree(self):
        """Set the tree for the derived quantity."""
        self.tree = self.parameter_space.vib_tree

    @property
    def n_dynamic_t_matrices(self):
        """Number of independent dynamic t-matrices."""
        return self.n_dynamic_values

    @property
    def n_static_t_matrices(self):
        """Number of independent static t-matrices."""
        return self.n_static_values

    @property
    def static_t_matrix_inputs(self):
        """Site-element and vibration amplitude of each static t-matrix."""
        # NB: includes offsets
        return [
            (node.site_element, vib_amp.item())
            for node, vib_amp in zip(
                self.static_reference_nodes,
                self.static_reference_nodes_values,
            )
        ]

    @property
    def dynamic_t_matrix_site_elements(self):
        """Site-element of each dynamic t-matrix."""
        return tuple(node.site_element for node in self.dynamic_reference_nodes)

    @property
    def t_matrix_map(self):
        """For each scatterer, 'static' or 'dynamic' and the t-matrix index."""
        return self.static_dynamic_map

    @property
    def is_dynamic_t_matrix(self):
        """Mask of scatterers whose t-matrix is dynamic."""
        return np.array([val == 'dynamic' for (val, id) in self.t_matrix_map])

    @property
    def t_matrix_id(self):
        """Index of each scatterer's t-matrix among dynamic or static ones."""
        return np.array([id for (val, id) in self.t_matrix_map])

    def __call__(self, vib_params, l_max, energy_ids):
        """Calculate the t-matrix for given vibration parameters.

        Parameters
        ----------
        vib_params : array-like
            Irreducible parameters related to vibration amplitudes.
        l_max : int
            Maximum angular momentum quantum number.
        energy_ids : array-like
            Indices of the energies for which to calculate the t-matrix.

        Returns
        -------
        array-like
            The calculated t-matrices for the given vibration parameters.
            Indexed as (energy_id, scatterer, l).
        """
        # vibration amplitudes in atomic units
        vib_amps_au = self.tree(vib_params)  # already in AU, don't convert
        # select the dynamic t-matrices based on the mask
        dynamic_t_matrices = vib_amps_au[self.is_dynamic_t_matrix]

        return calculate_t_matrices(
            self.context,
            l_max,
            self.batch_energies,
            self.phaseshifts,
            dynamic_t_matrices,
            energy_ids,
        )

    # TODO: static t-matrix calculation could be simplified and integrated with
    # the one in lib
    def _calculate_static_t_matrices(self, energies, batch_energies, max_l_max):
        # This is only done once - perform for maximum lmax and crop later
        energy_indices = jnp.arange(len(energies))
        static_t_matrix_inputs = self.static_t_matrix_inputs
        if not static_t_matrix_inputs:
            return jnp.array([])

        # Outer loop: iterate over energy indices with batching
        def energy_fn(e_idx):
            # For each energy, compute t-matrices for all static input pairs.
            # self._parameter_space.static_t_matrix_inputs is assumed to be a list
            # of (site_el, vib_amp) pairs.
            def compute_t(pair):
                site_el, vib_amp = pair
                return vib_dependent_tmatrix(
                    max_l_max,
                    self.phaseshifts[site_el][e_idx, : max_l_max + 1],
                    energies[e_idx],
                    vib_amp,
                )

            # Use a Python loop to compute for each pair and stack the results.
            # This loop is over a typically small list so it shouldn't be a
            # bottleneck.
            return jnp.stack(
                [compute_t(pair) for pair in static_t_matrix_inputs]
            )

        # Map over energies with the given batch size.
        return jax.lax.map(energy_fn, energy_indices, batch_size=batch_energies)
        # static_t_matrices has shape (num_energies, num_static_inputs, lm, ...),
        # which is equivalent to the original einsum('ael->eal') result.
