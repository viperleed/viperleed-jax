"""Module derived_quantities."""

__authors__ = ('Alexandra M. Imre (@alexmiame)',)
__created__ = '2025-06-24'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'


from dataclasses import dataclass
from functools import partial

import jax
import numpy as np
from jax import numpy as jnp
from viperleed.calc import LOGGER as logger

from viperleed_jax import (
    atomic_units,
    jax_config,  # noqa: F401  # Configure JAX
)
from viperleed_jax.lib import math
from viperleed_jax.lib.tensor_leed.propagator import (
    DETERMINANT_ATOL,
    OPERATION_ATOL,
    calc_propagator,
    calculate_propagators,
    symmetry_operations,
)
from viperleed_jax.transformation_tree.derived_quantities import (
    LinearPropagatedQuantity,
)
from viperleed_jax.transformation_tree.linear_transformer import LinearMap

# Allow for the rounding of offsets in VIBROCC (in Angstrom)
_SAME_DISPLACEMENT = 1e-5


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        'kappa',
        'static_propagators',
        'propagator_transpose_int',
        'symmetry_operations',
        'propagator_id',
        'is_dynamic_propagator',
    ],
    meta_fields=[],
)
@dataclass
class PropagatorContext:
    """Data that `calculate_propagators` needs besides the displacements.

    Attributes
    ----------
    kappa : array
        Complex wave number at each energy, in atomic units.
    static_propagators : array
        Pre-calculated propagators, first axis over the static reference
        displacements. Empty if there are none.
    propagator_transpose_int : array of int
        For each scatterer, 1 if the propagator must be transposed (the
        symmetry operation contains a mirror), otherwise 0.
    symmetry_operations : array
        For each scatterer, the factors that apply its symmetry operation
        when multiplied element-wise to the propagator.
    propagator_id : array of int
        For each scatterer, the index of its propagator among the dynamic
        or the static ones.
    is_dynamic_propagator : array of bool
        For each scatterer, whether its propagator is dynamic.
    """

    kappa: jnp.ndarray  # shape (n_energies,)
    static_propagators: jnp.ndarray  # shape (atom_basis, n_energies, lm, m)
    propagator_transpose_int: jnp.ndarray  # shape (atom_basis,)
    symmetry_operations: jnp.ndarray  # shape (atom_basis, lm, m)
    propagator_id: jnp.ndarray
    is_dynamic_propagator: jnp.ndarray


def _shares_starting_displacement(node):
    """Return whether all atoms below node.parent started together.

    Propagators of linked atoms are calculated from each other. This needs
    total displacements with the same relation as their changes in this
    block. It may not hold if the previous block had other constraints.
    """
    leaves = node.parent.leaves
    start = np.concatenate([leaf.starting_value for leaf in leaves])
    weights = np.vstack(
        [node.parent.transformer_to_descendent(leaf).weights for leaf in leaves]
    )
    common_start = np.linalg.pinv(weights) @ start
    return np.allclose(
        weights @ common_start, start, rtol=0, atol=_SAME_DISPLACEMENT
    )


def _orthogonal_in_plane_operation(operation):
    """Return the orthogonal operation that acts like `operation`.

    Orthogonal operations are returned unchanged. A projection (singular
    values 1 and 0), which links atoms sitting on a mirror line, is replaced
    by its orthogonal polar factor. A zero operation, which links atoms only
    along z, is replaced by the identity: these atoms have no in-plane
    displacement.

    Parameters
    ----------
    operation : numpy.ndarray, shape (2, 2)
        The in-plane operation.

    Returns
    -------
    numpy.ndarray, shape (2, 2)

    Raises
    ------
    ValueError
        If `operation` is singular, but neither zero nor a projection.
    """
    if np.allclose(operation, 0, rtol=0, atol=OPERATION_ATOL):
        return np.eye(2)
    if abs(np.linalg.det(operation)) > DETERMINANT_ATOL:
        return operation
    u, singular_values, vt = np.linalg.svd(operation)
    if not np.allclose(
        singular_values, (1.0, 0.0), rtol=0, atol=OPERATION_ATOL
    ):
        raise ValueError(
            'A singular in-plane symmetry operation must be a projection '
            f'(singular values 1 and 0), got {singular_values}.'
        )
    return u @ vt


def _maps_propagator(operation):
    """Return whether a propagator can be obtained with `operation`.

    This needs an operation that keeps z and does not mix it with the in-plane
    directions. Its in-plane block must be orthogonal, a projection or zero,
    i.e., it must have no singular values other than 1 and 0.

    Parameters
    ----------
    operation : numpy.ndarray, shape (3, 3)
        The operation on displacements (z, x, y).

    Returns
    -------
    bool
    """
    singular_values = np.linalg.svd(operation[1:, 1:], compute_uv=False)
    z_parts = np.concatenate((operation[0], operation[1:, 0]))
    return np.allclose(
        z_parts, (1, 0, 0, 0, 0), rtol=0, atol=OPERATION_ATOL
    ) and np.allclose(
        singular_values,
        np.round(singular_values).clip(0, 1),
        rtol=0,
        atol=OPERATION_ATOL,
    )


class Propagators(LinearPropagatedQuantity):
    """Propagators for the displacements of all scatterers.

    Propagators of scatterers with fixed displacements (static) are
    calculated once, during initialization. The others (dynamic) are
    calculated in each call. Scatterers whose displacements are related by
    symmetry can share a propagator, which is then transformed.

    Parameters
    ----------
    parameter_space : ParameterSpace
        The parameter space, with all trees finalized.
    kappa : array, shape (n_energies,)
        Complex wave number at each energy, in atomic units.
    energies : array, shape (n_energies,)
        The energies of the reference calculation in Hartree.
    batch_energies : int
        Number of energies to process at once.
    batch_atoms : int
        Number of displacements to process at once.
    max_l_max : int
        Highest angular momentum quantum number.
    use_symmetry : bool
        Whether to share propagators between scatterers. If False, calls
        calculate the propagator of every scatterer.
    """

    def __init__(
        self,
        parameter_space,
        kappa,
        energies,
        batch_energies,
        batch_atoms,
        max_l_max,
        use_symmetry,
    ):
        super().__init__(
            parameter_space=parameter_space,
            name='propagators',
            transformer_class=LinearMap,
            node_requirement=_shares_starting_displacement,
        )

        self.kappa = jnp.asarray(kappa)
        self.energies = jnp.asarray(energies)
        self.batch_energies = batch_energies
        self.batch_atoms = batch_atoms
        self.max_l_max = max_l_max
        self.use_symmetry = use_symmetry

        logger.debug(
            f'Pre-calculating {self.n_static_values} static propagator(s).'
        )
        static_propagators = self._calculate_static_propagators()

        # rotation angles
        propagator_symmetry_operations, propagator_transpose = (
            self._propagator_rotation_factors()
        )
        self.propagator_symmetry_operations = jnp.asarray(
            propagator_symmetry_operations
        )
        # NB: Using an integer array here because there seems so be some kind of
        # bug where jax.jit would flip on of the boolean values for some
        # cases.
        propagator_transpose_int = propagator_transpose.astype(jnp.int32)

        self.context = PropagatorContext(
            is_dynamic_propagator=self.is_dynamic_propagator,
            propagator_id=self.propagator_id,
            kappa=self.kappa,
            static_propagators=static_propagators,
            propagator_transpose_int=propagator_transpose_int,
            symmetry_operations=self.propagator_symmetry_operations,
        )

    @property
    def reference_transformers(self):
        """Return a list of transformers for the reference leaves."""
        return [
            self.tree.root.transformer_to_descendent(leaf)
            for leaf in self.dynamic_reference_nodes
        ]

    def _set_tree(self):
        """Set the tree for the derived quantity."""
        self.tree = self.parameter_space.geo_tree

    def _get_shared_origin(self, node):
        """Return the node below which `node` shares its propagator.

        Leaves whose propagator cannot be obtained from that of the reference
        leaf are their own origin, i.e., their propagator is calculated.
        """
        origin = super()._get_shared_origin(node)
        operation = self._transformation_from_to(
            self._reference_leaf(origin), node
        ).weights
        return origin if _maps_propagator(operation) else node

    @property
    def is_dynamic_propagator(self):
        """Mask of scatterers whose propagator is dynamic."""
        return np.array(
            [val == 'dynamic' for (val, id) in self.static_dynamic_map]
        )

    @property
    def propagator_id(self):
        """Index of each scatterer's propagator among dynamic or static ones."""
        return np.array([id for (val, id) in self.static_dynamic_map])

    @property
    def static_propagator_inputs(self):
        """Displacements for which static propagators are calculated."""
        return self.static_reference_nodes_values

    @property
    def propagator_plane_symmetry_operations(self):
        """Alias of `leaf_plane_symmetry_operations`."""
        return self.leaf_plane_symmetry_operations

    @property
    def leaf_plane_symmetry_operations(self):
        """Return the in-plane symmetry operations for each leaf.

        Operations are given with respect to the reference displacement (i.e.
        the one for which the propagator is calculated).
        """
        return tuple(
            sym_op.weights[1:, 1:] for sym_op in self._arg_transformers
        )

    def _propagator_rotation_factors(self):
        # The operations of the tree act on displacements in the frame of
        # the parameter tree, whereas propagators are calculated for
        # displacements in atomic_units, which flip y. In that frame an
        # operation R reads F @ R @ F, with F = diag(1, -1). F is orthogonal,
        # so taking the polar factor commutes with this conjugation.
        flip_y = np.diag([1.0, -1.0])
        ops = [
            symmetry_operations(
                self.max_l_max,
                flip_y @ _orthogonal_in_plane_operation(plane_sym_op) @ flip_y,
            )
            for plane_sym_op in self.propagator_plane_symmetry_operations
        ]
        symmetry_tensors = np.array([op[0] for op in ops])
        mirror_propagators = np.array([op[1] for op in ops])

        return symmetry_tensors, mirror_propagators

    def __call__(self, geo_params, energy_ids):
        """Calculate propagators."""
        if self.use_symmetry:
            starts = [
                leaf.starting_value for leaf in self.dynamic_reference_nodes
            ]
            # The reshape is for a block without geometric displacements
            displacements_angstrom = jnp.array(
                [
                    trafo(geo_params) + start
                    for trafo, start in zip(self.reference_transformers, starts)
                ]
            ).reshape(-1, 3)
            displacements_au = atomic_units.to_internal_displacement_vector(
                displacements_angstrom
            )

        else:
            displacements_angstrom = self.tree(jnp.asarray(geo_params))
            # Convert displacements to atomic units.
            displacements_au = atomic_units.to_internal_displacement_vector(
                displacements_angstrom
            )

        return calculate_propagators(
            self.context,
            displacements_au,
            energy_ids,
            self.batch_energies,
            self.batch_atoms,
            self.max_l_max,
            self.use_symmetry,
        )

    def _calculate_static_propagators(self):
        # Convert static propagator inputs to an array.
        static_inputs = self.static_propagator_inputs
        if len(static_inputs) == 0:
            # If there are no static inputs, store an empty array.
            return jnp.array([])

        displacements_ang = jnp.asarray(static_inputs)
        displacements_au = atomic_units.to_internal_displacement_vector(
            displacements_ang
        )
        spherical_harmonics_components = jnp.array(
            [
                math.spherical_harmonics_components(self.max_l_max, disp)
                for disp in displacements_au
            ]
        )

        # Outer loop: iterate over energy indices.
        def energy_fn(e_idx):
            # For each energy, iterate over all displacements.
            def displacement_fn(i):
                disp = displacements_au[i]
                comps = spherical_harmonics_components[i]
                return calc_propagator(
                    self.max_l_max,
                    disp,
                    comps,
                    self.kappa[e_idx],
                )

            return jax.lax.map(
                displacement_fn,
                jnp.arange(displacements_au.shape[0]),
                batch_size=self.batch_atoms,
            )

        # Map over energies with the specified batch size.
        static_propagators = jax.lax.map(
            energy_fn,
            jnp.arange(len(self.energies)),
            batch_size=self.batch_energies,
        )
        # The result has shape (num_energies, num_displacements, ...).
        # Use einsum to swap axes so that the final shape is
        # (num_displacements, num_energies, ...), matching the original ordering
        return jnp.einsum('ed...->de...', static_propagators)
