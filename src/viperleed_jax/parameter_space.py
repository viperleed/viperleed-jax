"""Module parameter_space."""

__authors__ = ('Alexandra M. Imre (@alexmiame)',)
__created__ = '2024-09-02'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import logging
import numpy as np
from viperleed.calc.classes.perturbation_mode import PerturbationMode

logger = logging.getLogger(__name__)

from viperleed_jax.transformation_tree import (
    geo_parameters,
    meta_parameters,
    occ_parameters,
    vib_parameters,
    tree,
)
from viperleed_jax.transformation_tree.displacement_tree_layers import (
    DisplacementTreeLayers,
)


from anytree import RenderTree
from anytree.exporter import UniqueDotExporter
from copy import deepcopy

from viperleed_jax.transformation_tree.linear_transformer import (
    LinearMap,
)
from viperleed_jax.transformation_tree.nodes import LinearConstraintNode


class ParameterSpace:
    """Parameter space for the LEED calculator.

    Holds one transformation tree each for V0r (meta parameters), geometry,
    vibrations, and occupations. The trees map the free parameters, which are
    normalized to the range from 0 to 1, to the physical parameters of each
    scatterer. Symmetry constraints are set up during initialization. Offsets
    and the constraints and ranges of a search block are added with
    `apply_offsets` and `apply_search_segment`.

    Vectors of free parameters are always in the order V0r, geometry,
    vibrations, occupations.

    Parameters
    ----------
    atom_basis : AtomBasis
        The scatterers that the parameters describe.
    rpars : Rparams
        The run parameters from viperleed.calc. Used for the range of V0r and
        its best value from a previous optimization.

    Attributes
    ----------
    meta_tree : MetaTree
        Tree for V0r.
    geo_tree : GeoTree
        Tree for the displacements.
    vib_tree : VibTree
        Tree for the vibration amplitudes.
    occ_tree : OccTree
        Tree for the occupations.
    trees : tuple
        All trees, in the order of the free parameters.

    Notes
    -----
    Since the transformations in the tree are linear, and the user has to
    specify bounds for all parameters, the center of the parameter space may not
    be 'centered' around the point of the reference calculation (three points
    are not necessarily on a straight line!). This is can be true even if no
    explicit offsets are given.
    For an example, consider an alloy that (in the) reference calculation has a
    25/75% occupation of two elements. If the user specifies bounds of 0-100%
    for the two elements, the center of the parameter space will be at 50%
    occupation of both elements, which is not the same as the reference
    calculation!
    """

    def __init__(self, atom_basis, rpars):
        self._displacements_applied = False
        self.atom_basis = atom_basis

        self._previous_best_v0r = rpars.best_v0r

        # create the meta parameter subtree
        self.meta_tree = meta_parameters.MetaTree()
        # set V0r bounds from Rparams object
        self.meta_tree.apply_bounds(rpars)
        # apply roots – TODO: move to meta tree class methods
        self.meta_tree._create_root()

        # create the structural trees - this automatically sets up all the
        # symmetry constraints
        self.vib_tree = vib_parameters.VibTree(atom_basis)
        self.geo_tree = geo_parameters.GeoTree(atom_basis)
        self.occ_tree = occ_parameters.OccTree(atom_basis)

        self.trees = (
            self.meta_tree,
            self.geo_tree,
            self.vib_tree,
            self.occ_tree,
        )

    def apply_search_segment(self, search_block):
        """
        Parse the search block from the displacements file.

        Parameters
        ----------
        search_block
        """
        if self._displacements_applied:
            raise ValueError('Displacements have already been applied.')

        # first, parse the constraints
        self._parse_constraints(search_block)

        # parse and set the bounds & check for symmetry violations
        self._parse_bounds(search_block)

        # apply the implicit constraints & create the subtree root
        for subtree in (self.geo_tree, self.vib_tree, self.occ_tree):
            subtree.apply_implicit_constraints()
            subtree.finalize_tree()

        self._displacements_applied = True

        # check if subtrees are centered
        for subtree in (self.geo_tree, self.vib_tree, self.occ_tree):
            if not subtree.is_centered():
                logger.warning('Parameter space is not centered.')

    def apply_offsets(self, offsets_block):
        """
        Parse the offsets block from the DISPLACEMENTS file.

        Parameters
        ----------
        offsets_block
        """
        for line in offsets_block.lines:
            if line.mode_token.mode == 'geo':
                self.geo_tree.apply_offsets(line)
            elif line.mode_token.mode == 'vib':
                self.vib_tree.apply_offsets(line)
            elif line.mode_token.mode == 'occ':
                self.occ_tree.apply_offsets(line)
            else:
                msg = f'Unknown offset mode: {line.mode_token.mode}'
                raise ValueError(msg)

    def _parse_bounds(self, search_block):
        """Parse bounds from the DISPLACEMENTS file."""
        # Geometric bounds
        for line in search_block.geo_delta_lines:
            self.geo_tree.apply_bounds_line(line)
        self.geo_tree.apply_bounds()
        # Vibration bounds
        for line in search_block.vib_delta_lines:
            self.vib_tree.apply_bounds_line(line)
        self.vib_tree.apply_bounds()
        # Occupation bounds
        for line in search_block.occ_delta_lines:
            self.occ_tree.apply_bounds_line(line)
        self.occ_tree.apply_bounds()

    def _parse_constraints(self, search_block):
        """Parse constraints from the DISPLACEMENTS file."""
        for constraint_line in search_block.explicit_constraint_lines:
            if constraint_line.mode_token.mode is PerturbationMode.GEO:
                self.geo_tree.apply_explicit_constraint(constraint_line)
            elif constraint_line.mode_token.mode is PerturbationMode.VIB:
                self.vib_tree.apply_explicit_constraint(constraint_line)
            elif constraint_line.mode_token.mode is PerturbationMode.OCC:
                self.occ_tree.apply_explicit_constraint(constraint_line)
            elif constraint_line.mode_token.mode is PerturbationMode.DOM:
                raise NotImplementedError(
                    'Domain constraints are not supported yet.'
                )
            else:
                msg = f'Unknown constraint mode: {constraint_line.mode_token}'
                raise ValueError(msg)

    def _free_params_up_to_layer(self, layer):
        """Return the number of free parameters in all trees up to a layer."""
        free_params = []
        for subtree in self.trees:
            layer_roots = subtree.roots_up_to_layer(layer)
            free_params.append(int(sum(node.dof for node in layer_roots)))
        return free_params

    @property
    def dynamic_displacements_transformers(self):
        """Transformers for dynamic displacements, from the geometry tree."""
        return self.geo_tree.dynamic_displacements_transformers()

    @property
    def v0r_transformer(self):
        """Function that returns the transformer from V0r parameters to V0r."""
        return self.meta_tree.collapsed_transformer

    @property
    def n_free_params(self):
        """Returns the total number of free parameters in the parameter space."""
        if not self._displacements_applied:
            raise ValueError(
                'Displacements must be applied before counting '
                'free parameters.'
            )
        return sum(self._free_params_up_to_layer(DisplacementTreeLayers.Root))

    @property
    def n_user_constrained_params(self):
        """Returns the number of parameters left after user constraints."""
        if not self._displacements_applied:
            raise ValueError(
                'Displacements must be applied before counting '
                'user constrained parameters.'
            )
        return sum(
            self._free_params_up_to_layer(
                DisplacementTreeLayers.User_Constraints
            )
        )

    @property
    def n_symmetry_constrained_params(self):
        """Returns the total number of symmetry constrained parameters.

        This method calculates the total number of symmetry constrained
        parameters by summing up the number of symmetry constrained
        parameters from different parameter subtrees.

        Returns
        -------
            int: The total number of symmetry constrained parameters.
        """
        return sum(
            self._free_params_up_to_layer(DisplacementTreeLayers.Symmetry)
        )

    @property
    def n_base_params(self):
        """Returns the total number of base parameters.

        This method calculates the sum of the number of base parameters from
        different parameter subtrees.

        Returns
        -------
            int: The total number of base parameters.
        """
        return sum(self._free_params_up_to_layer(DisplacementTreeLayers.Base))

    @property
    def n_atom_basis(self):
        """Number of scatterers in the atom basis."""
        return len(self.atom_basis)

    @property
    def propagator_plane_symmetry_operations(self):
        """In-plane symmetry operations of the leaves of the geometry tree."""
        return self.geo_tree.leaf_plane_symmetry_operations

    @property
    def site_elements(self):
        """All combinations of site and element in the atom basis."""
        return self.atom_basis.site_elements

    @property
    def is_dynamic_scatterer(self):
        """Mask of scatterers with a dynamic t-matrix or propagator."""
        return np.logical_or(
            self.is_dynamic_t_matrix, self.is_dynamic_propagator
        )

    @property
    def dynamic_scatterer_id(self):
        """Indices of the dynamic scatterers in the atom basis."""
        return np.arange(self.n_atom_basis)[self.is_dynamic_scatterer]

    @property
    def static_scatterer_id(self):
        """Indices of the static scatterers in the atom basis."""
        return np.arange(self.n_atom_basis)[~self.is_dynamic_scatterer]

    @property
    def dynamic_scatterer_propagator_id(self):
        """Propagator indices of the dynamic scatterers."""
        return self.propagator_id[self.is_dynamic_scatterer]

    @property
    def dynamic_scatterer_t_matrix_id(self):
        """Indices of the t-matrices of the dynamic scatterers."""
        return self.t_matrix_id[self.is_dynamic_scatterer]

    @property
    def n_dynamic_scatterers(self):
        """Number of dynamic scatterers."""
        return np.sum(self.is_dynamic_scatterer)

    @property
    def n_static_scatterers(self):
        """Number of static scatterers."""
        return np.sum(~self.is_dynamic_scatterer)

    @property
    def n_param_split(self):
        """Numbers of free parameters, in the order (V0r, geo, vib, occ)."""
        return tuple(
            sum(root.dof for root in tree.roots) for tree in self.trees
        )

    @property
    def info(self):
        """
        Return a string containing information about the parameter space size.

        Returns a string containing information about the number of free
        parameters, user constrained parameters, symmetry constrained
        parameters, and total parameters.

        Returns
        -------
            str: Information about the parameters.
        """
        n_root_params = self._free_params_up_to_layer(
            DisplacementTreeLayers.Root
        )
        n_user_params = self._free_params_up_to_layer(
            DisplacementTreeLayers.User_Constraints
        )
        n_sym_params = self._free_params_up_to_layer(
            DisplacementTreeLayers.Symmetry
        )
        n_base_params = self._free_params_up_to_layer(
            DisplacementTreeLayers.Base
        )

        def format(n_params):
            return (
                f'({n_params[0]} V0r, '
                f'{n_params[1]} geo, '
                f'{n_params[2]} vib, '
                f'{n_params[3]} occ)'
            )

        return (
            'Free parameters (implicit constraints):'
            f'\n{self.n_free_params}\t{format(n_root_params)}\n'
            'User constrained parameters:'
            f'\n{self.n_user_constrained_params}\t{format(n_user_params)}\n'
            'Symmetry constrained parameters:'
            f'\n{self.n_symmetry_constrained_params}\t{format(n_sym_params)}\n'
            'Total parameters:\n'
            f'{self.n_base_params}\t{format(n_base_params)}\n'
        )

    def split_free_params(self):
        """Return a function to split free parameters into categories.

        Returns
        -------
        fn: Callable
            A function
            free_params -> (v0r_params, geo_params, vib_params, occ_params)
        """
        n_split = self.n_param_split
        n_total = self.n_free_params

        def compute(free_params):
            if len(free_params) != n_total:
                raise ValueError('Number of free parameters does not match.')
            i0 = 0
            i1 = n_split[0]
            i2 = i1 + n_split[1]
            i3 = i2 + n_split[2]
            v0r_params = free_params[i0:i1]
            vib_params = free_params[i1:i2]
            geo_params = free_params[i2:i3]
            occ_params = free_params[i3:]
            return v0r_params, vib_params, geo_params, occ_params

        return compute

    def reference_parameters(self):
        """Return the reference parameters of the parameter space.

        Returns
        -------
        np.ndarray
            The reference parameters of the parameter space.
        """
        if not self._displacements_applied:
            raise ValueError(
                'Displacements must be applied before getting '
                'reference parameters.'
            )

        # get the reference parameters from all trees
        reference_parameters = []

        # treat V0r separately
        if self._previous_best_v0r is None:
            # if no previous best V0r is set, use the default value of 0.0
            previous_best_v0r = np.array([0.0])
        else:
            previous_best_v0r = np.array([self._previous_best_v0r])
        v0r_transform = self.meta_tree.root.transformer_to_descendent(
            self.meta_tree.v0r_node
        )
        inverse_v0r_transform = v0r_transform.pseudo_inverse()
        v0r_ref = inverse_v0r_transform(previous_best_v0r)
        reference_parameters.append(v0r_ref)

        for subtree in (self.geo_tree, self.vib_tree, self.occ_tree):
            try:
                tree_ref_param = subtree.reference_parameters()
            except ValueError:
                # unable to get reference parameters, default to 0.5
                tree_ref_param = np.array([0.5] * subtree.root.dof)
            reference_parameters.append(tree_ref_param)
        return np.concatenate(reference_parameters)

    def _dummy_parent(self):
        subtree_roots = [
            deepcopy(self.meta_tree.root),
            deepcopy(self.geo_tree.root),
            deepcopy(self.vib_tree.root),
            deepcopy(self.occ_tree.root),
        ]

        dof_sum = sum(node.dof for node in subtree_roots)

        # dummy parent node to hold the subtrees
        # can have arbitrary transformers
        return LinearConstraintNode(
            dof=dof_sum,
            layer=DisplacementTreeLayers.Root,
            name='Parameter Space',
            children=subtree_roots,
            transformers=[
                LinearMap(np.eye(node.dof, dof_sum)) for node in subtree_roots
            ],
        )

    def graphical_export(self, filename, export_options):
        """Create and save a graphical representation of the tree to file."""
        # use the dummy parent of the parameter space
        dummy_parent = self._dummy_parent()
        # save to PDF
        tree.save_tree_diagram_pdf(dummy_parent, filename, export_options)

    def __repr__(self):
        """Return a string representation of the parameter space."""
        dummy_parent = self._dummy_parent()
        return RenderTree(dummy_parent).by_attr()

    def get_parameter_names(self):
        """Return a list of parameter names in the parameter space.

        This can be used to identify what each parameter corresponds to for
        e.g. plotting purposes.
        """
        if not self._displacements_applied:
            raise ValueError(
                'Displacements must be applied before getting parameter names.'
            )

        parameter_names = []

        # other parameters
        for tree in (
            self.meta_tree,
            self.geo_tree,
            self.vib_tree,
            self.occ_tree,
        ):
            parameter_names.extend(tree.get_parameter_names())

        return parameter_names
