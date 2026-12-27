"""Module vib_parameters."""

__authors__ = ('Alexandra M. Imre (@alexmiame)',)
__created__ = '2024-09-09'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

import numpy as np

from viperleed_jax.lib.math import EPS
from .displacement_tree_layers import DisplacementTreeLayers
from .linear_transformer import AffineTransformer, LinearMap
from .nodes import (
    AtomicLinearNode,
    ImplicitLinearConstraintNode,
    LinearConstraintNode,
)
from .reduced_space import Zonotope
from .tree import (
    DisplacementTree,
    reject_fixed_range,
)
from viperleed.calc import LOGGER as logger


class VibLeafNode(AtomicLinearNode):
    """Represents a leaf node with vibrational parameters."""

    def __init__(self, atom):
        dof = 1
        super().__init__(dof=dof, atom=atom)
        self._name = f'vib (At_{self.num},{self.site},{self.element})'
        self.ref_vib_amp = self.starting_value = atom.starting_vib_amp


class VibConstraintNode(LinearConstraintNode):
    """Represents a constraint node for vibrational parameters."""

    def __init__(self, children, name, layer, dof=1, transformers=None):
        if dof != 1:
            raise ValueError('Vibrational constraints must have dof=1.')

        if transformers is None:
            # default to identity
            transformers = [LinearMap(np.eye(1), (1,)) for _ in children]
        super().__init__(
            dof=dof,
            name=name,
            children=children,
            layer=layer,
            transformers=transformers,
        )


class VibSymmetryConstraint(VibConstraintNode):
    """Class for linking vibrations of symmetry equivalent atoms."""

    def __init__(self, children):
        # check that all children are leaf nodes and share a site-element
        if not all(isinstance(child, VibLeafNode) for child in children):
            raise ValueError('Children must be VibLeaf nodes.')
        if not all(
            child.site_element == children[0].site_element for child in children
        ):
            raise ValueError('Children must have the same site-element.')
        self.ref_vib_amp = children[0].ref_vib_amp
        self.site_element = children[0].site_element
        dof = 1

        super().__init__(
            dof=dof,
            children=children,
            transformers=[
                AffineTransformer(
                    weights=np.array([[1.0]]), biases=np.array([0.0])
                )
                for _ in children
            ],
            name='Sym.',
            layer=DisplacementTreeLayers.Symmetry,
        )


class VibTree(DisplacementTree):
    """Tree for vibrational parameters.

    Calling the tree returns the vibration amplitude of each scatterer in
    Angstrom.

    Parameters
    ----------
    atom_basis : AtomBasis
        The atom basis to be used for the tree.
    """

    def __init__(self, atom_basis):
        self._leaf_node = VibLeafNode
        self._symmetry_node = VibSymmetryConstraint

        super().__init__(
            atom_basis,
            name='Vibrational Parameters',
            root_node_name='vib root',
            perturbation_type='vib',
        )

    @property
    def _ref_vib_amplitudes(self):
        """Return the reference vibrational amplitudes for all leaves."""
        return np.array([leaf.ref_vib_amp for leaf in self.leaves])

    def _zonotope_from_bounds_line(self, vib_delta_line, primary_leaf):
        reject_fixed_range(vib_delta_line.range, vib_delta_line)
        vib_range = np.array(
            [[vib_delta_line.range.start, vib_delta_line.range.stop]]
        ).T

        # check if the range would go below zero amplitude
        root = primary_leaf.root
        offset = root.transformer_to_descendent(primary_leaf)(
            np.zeros(root.dof)
        )
        if any(primary_leaf.ref_vib_amp + offset + vib_range < 0):
            msg = (
                f'Vibrational range {vib_delta_line} would lead to '
                'below zero amplitude. Please adjust the range or the offset.'
            )
            logger.error(msg)
            raise ValueError(msg)

        return Zonotope(
            basis=np.array([[1.0]]),  # 1D zonotope
            ranges=vib_range,
            offset=None,
        )

    def finalize_tree(self):
        """Finish setting up the tree, and check the vib. amplitudes.

        In addition to the check of each range, this covers atoms with an
        offset but no range, and those that are linked to a range.
        """
        super().finalize_tree()
        transformer = self._raw_leaf_transformers
        lowest = (
            np.minimum(transformer.weights, 0).sum(axis=1)
            + transformer.biases
            + self._ref_vib_amplitudes
        )
        if any(lowest < -EPS):
            leaf = self.leaves[np.argmin(lowest)]
            msg = (
                f'The offsets and ranges for {leaf.name} would lead to a '
                f'below zero amplitude ({lowest.min():.4f}). Please adjust '
                'the range or the offset.'
            )
            logger.error(msg)
            raise ValueError(msg)

    def _post_process_values(self, raw_values):
        # add vibrational amplitudes at the start to raw values (vib deltas)
        return raw_values + self._ref_vib_amplitudes

    def is_centered(self):
        """Check if the vibrational tree is centered."""
        super().is_centered()
        centered_vibrations = self(np.array([0.5] * self.root.dof))
        return (
            np.sum(np.abs(centered_vibrations - self._ref_vib_amplitudes)) < EPS
        )

    @property
    def ref_calc_values(self):
        """Return the reference calculation values for all leaves."""
        return np.array([leaf.ref_vib_amp for leaf in self.leaves])

    def _parameter_name(self, leaf, test_array):
        # perform sanity checks
        super()._parameter_name(leaf, test_array)
        # no need to distinguish further scalar vib parameters
        return f'At #{leaf.num} ({leaf.element}) vib'
