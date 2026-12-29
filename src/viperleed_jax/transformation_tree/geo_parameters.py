"""Module geo_parameters."""

__authors__ = ('Alexandra M. Imre (@alexmiame)',)
__created__ = '2024-08-30'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import numpy as np
import scipy

from viperleed_jax.lib.math import EPS
from viperleed_jax.lib.matrix import XYZ_TO_ZXY
from .displacement_tree_layers import DisplacementTreeLayers
from .linear_transformer import LinearMap
from .nodes import (
    AtomicLinearNode,
    ImplicitLinearConstraintNode,
    LinearConstraintNode,
)
from .reduced_space import Zonotope
from .tree import (
    DisplacementTree,
    direction_vectors_zxy,
    reject_fixed_range,
)


class GeoLeafNode(AtomicLinearNode):
    """Represents a leaf node with geometric parameters."""

    def __init__(self, atom):
        dof = 3
        super().__init__(dof=dof, atom=atom)
        self.symrefm = atom.atom.symrefm
        self.starting_value = atom.starting_displacement
        self._name = f'#{self.num} ({self.element})'


class GeoConstraintNode(LinearConstraintNode):
    """Base constraint node for geometric parameters."""

    def __init__(
        self,
        dof,
        children,
        transformers,
        layer,
        name='unnamed',
    ):
        self.dof = dof

        if transformers is None:
            raise ValueError(
                'Transformers must be provided for '
                'geometric constraint nodes.'
            )
        super().__init__(
            dof=dof,
            name=name,
            children=children,
            transformers=transformers,
            layer=layer,
        )


class GeoSymmetryConstraint(GeoConstraintNode):
    """Constraint node for symmetry constraints on geometric parameters.

    Symmetry constraints are the first layer of constraints applied to the
    geometric leaf nodes. They are link atoms based on symmetry relations and
    always reduce the number of free parameters to a maximum of 3.
    All transformers must therefore have in_dim=3 and the bias must be zero.
    Further properties of the transformer are determined by the symmetry and
    the allowed directions of movement.
    The viperleed.calc symmetry recognition gives atoms the attributes `symrefm`
    and `freedir`. `freedir` determines the allowed directions of movement, and
    `symrefm` is the symmetry operation that links the atoms that are symmetry
    linked.
    """

    def __init__(self, children):
        # transformers may not be provided, as they must be determined from the
        # symmetry operations
        if not children:
            raise ValueError('Symmetry constraints must have children')

        # make sure that all children are leaf nodes
        if not all(isinstance(child, GeoLeafNode) for child in children):
            raise ValueError(
                'Symmetry constraints can only be applied to '
                'geometric leaf nodes.'
            )

        # check that all children are in the same linklist
        linklist = children[0].atom.atom.linklist
        if not all(child.atom.atom in linklist for child in children):
            raise ValueError(
                'Symmetry linked atoms must be in the same "linklist"'
            )

        # irrespective of the symmetry the transformer bias so we use a map
        transformers = []

        # how to proceed is determined by the freedir attribute
        # NB: this is a weird attribute and will be changed in the future
        # Currently freedir can be either an int (specifically 0 or 1, implying
        # z-only or completely free movement) or a 1D array of shape (2,)
        # (implying 1D in-plane movement in addition to z)
        freedir = children[0].atom.atom.freedir
        if isinstance(freedir, int) and freedir == 0:
            # check that all children have the same freedir
            if not all(child.atom.atom.freedir == 0 for child in children):
                raise ValueError(
                    'All symmetry linked atoms must have the same '
                    'freedir attribute.'
                )
            # z-only movement
            dof = 1
            name = 'Sym. (z-only)'
            for child in children:
                # set the symmetry linking matrix and direct transfer of z
                weights = np.array([1.0, 0.0, 0.0]).reshape((3, 1))
                transformers.append(LinearMap(weights, (3,)))

        elif isinstance(freedir, int) and freedir == 1:
            # check that all children have the same freedir
            if not all(child.atom.atom.freedir == 1 for child in children):
                raise ValueError(
                    'All symmetry linked atoms must have the same '
                    'freedir attribute.'
                )
            # free in-plane movement in addition to z
            dof = 3
            name = 'Sym. (free)'

            for child in children:
                # set the symmetry linking matrix and direct transfer of z
                weights = np.identity(3)
                weights[1:3, 1:3] = child.symrefm
                transformers.append(LinearMap(weights, (3,)))

        elif freedir.shape == (2,):
            # check that all children have the same freedir shape
            if not all(
                child.atom.atom.freedir.shape == (2,) for child in children
            ):
                raise ValueError(
                    'All symmetry linked atoms must have the same '
                    'freedir attribute.'
                )
            # 1D in-plane movement in addition to z
            dof = 2
            name = 'Sym. (1D in-plane)'

            # To get the in-plane direction, we proceed as follows:
            # 1) determine the reference atom of the symmetry link
            # (first in linklist).
            # 2) get the freedir vector of that atom and determine a reference
            # in-plane vector as:
            #   np.linalg.inv(ref_atom.symrefm) @  ab_cell @ freedir
            # where ab_cell is the in-plane unit cell.
            # 3) For all linked atoms, the in-plane vector is obtained by
            # applying the respective symrefm the the reference in-plane vector.
            # Note: we cannot simply use the freedir alone for all atoms, as
            # it's missing a sign for the in-plane movement, and thus may
            # not be correctly oriented for all atoms in the link.

            # plane unit cell
            ab_cell = children[0].atom.atom.slab.ab_cell

            # ref in plane atom
            ref_atom = children[0].atom.atom.linklist[0]
            ref_freedir = ref_atom.freedir
            ref_in_plane_vec = (np.linalg.inv(ref_atom.symrefm)
                                @ ab_cell @ ref_freedir)
            ref_in_plane_vec = ref_in_plane_vec / np.linalg.norm(
                ref_in_plane_vec
            )

            for child in children:
                in_plane_vec = child.symrefm @ ref_in_plane_vec
                weights = np.array([[1.0, 0.0], [0.0, np.nan], [0.0, np.nan]])
                weights[1:3, 1] = in_plane_vec
                transformers.append(LinearMap(weights, (3,)))
        else:
            raise ValueError(
                'freedir attribute must be 0, 1, or have shape (2,)'
            )

        super().__init__(
            dof=dof,
            children=children,
            transformers=transformers,
            name=name,
            layer=DisplacementTreeLayers.Symmetry,
        )


class GeoLinkedConstraint(GeoConstraintNode):
    """Class for explicit links of geometric parameters."""

    # TODO: this needs to be adapted if we allow partial directional linking
    # e.g. linking z coordinates of two atoms, but not x and y
    # TODO: furthermore: linking of atoms in the same direction, but with
    #       different magnitudes would also be problematic! – check math for this
    #       case. I'm not sure if the propagators are linear with respect to the
    #       length of the displacement vector
    # If either of these is implemented, the children will not share a propagator
    def __init__(self, children, name):
        # check that all children have the same dof
        if len({child.dof for child in children}) != 1:
            raise ValueError('Children must have the same dof.')
        dof = children[0].dof

        # transformers can be identity
        transformers = [LinearMap(np.eye(dof), (dof,)) for _ in children]
        super().__init__(
            dof=dof,
            children=children,
            transformers=transformers,
            name=f"CONSTRAIN '{name}'",
            layer=DisplacementTreeLayers.User_Constraints,
        )


class GeoTree(DisplacementTree):
    """Tree for geometric parameters, i.e., atomic displacements.

    Calling the tree returns the displacements with respect to the
    reference calculation, shape (n_scatterers, 3). They are in Angstrom and
    LEED coordinates (z, x, y), with positive z into the bulk.

    Parameters
    ----------
    atom_basis : AtomBasis
        The atom basis to be used for the tree.
    """

    def __init__(self, atom_basis):
        self._leaf_node = GeoLeafNode
        self._symmetry_node = GeoSymmetryConstraint

        super().__init__(
            atom_basis,
            name='Geometric Parameters',
            root_node_name='geo root',
            perturbation_type='geo',
        )

        unlinked_site_el_nodes = [node for node in self.leaves if node.is_root]
        for node in unlinked_site_el_nodes:
            self.nodes.append(GeoSymmetryConstraint(children=[node]))

    def _zonotope_from_bounds_line(self, geo_delta_line, primary_leaf):
        reject_fixed_range(geo_delta_line.range, geo_delta_line)
        # get vector and range information from the GEO_DELTA line
        vectors = direction_vectors_zxy(geo_delta_line.direction, primary_leaf)
        n_vectors = len(vectors)

        ranges = np.vstack(
            [
                np.full(n_vectors, geo_delta_line.range.start),
                np.full(n_vectors, geo_delta_line.range.stop),
            ]
        )
        return Zonotope(
            basis=vectors.T,  # one vector per column
            ranges=ranges,
            offset=None,
        )

    def _post_process_values(self, raw_values):
        # reshape to (n_atoms, 3), and add the result of the previous block
        displacements = super()._post_process_values(raw_values)
        return displacements.reshape(-1, 3) + self.ref_calc_values

    def is_centered(self):
        """Check if the geometric tree is centered."""
        super().is_centered()
        mid_range_displacements = self(np.array([0.5] * self.root.dof))
        return (
            np.sum(np.abs(mid_range_displacements - self.ref_calc_values))
            < EPS
        )

    @property
    def ref_calc_values(self):
        """Return the displacements at the start, i.e., at zero change."""
        return np.array([leaf.starting_value for leaf in self.leaves])

    @property
    def _raw_ref_values(self):
        return np.zeros_like(self.ref_calc_values)

    def _parameter_name(self, leaf, test_array):
        # perform sanity checks
        super()._parameter_name(leaf, test_array)
        leaf_transformer = self.root.transformer_to_descendent(leaf)
        # evaluate which directions are affected by the test_array
        action = leaf_transformer.weights @ test_array
        action = action / scipy.linalg.norm(action)
        dir_label = _direction_label_from_vector(action.flatten())
        return f'At #{leaf.num} ({leaf.element}) {dir_label}'


def _direction_label_from_vector(vector):
    """Return the label of a zxy vector in user coordinates.

    The label is the direction in which the atom moves when the
    parameter increases, with positive z away from the bulk.
    """
    vector_xyz = XYZ_TO_ZXY.T @ vector
    for label, axis in zip('xyz', np.eye(3)):
        if np.allclose(vector_xyz, axis):
            return label
        if np.allclose(vector_xyz, -axis):
            return f'-{label}'

    # if not aligned with primary axes, return full vector
    x, y, z = vector_xyz + 0.0
    return f'xyz({x:.2f},{y:.2f},{z:.2f})'
