"""Tests for the abstract transformation tree."""

__authors__ = ('Alexandra Mia Imre (@alexmiame)',)
__created__ = '2024-11-25'

import numpy as np
import pytest

from viperleed_jax.transformation_tree.displacement_tree_layers import (
    DisplacementTreeLayers,
)
from viperleed_jax.transformation_tree.linear_transformer import (
    AffineTransformer,
)
from viperleed_jax.transformation_tree.nodes import (
    ImplicitLinearConstraintNode,
    LinearConstraintNode,
    LinearLeafNode,
)
from viperleed_jax.transformation_tree.reduced_space import Zonotope
from viperleed_jax.transformation_tree.tree import (
    LinearTree,
    TransformationTree,
)


# Test Abstract Base Class
def test_abstract_transformation_tree():
    with pytest.raises(TypeError):
        TransformationTree(name='Abstract Tree', root_node_name='Root')


class SimpleLinearTree(LinearTree):
    """Smallest concrete LinearTree. Its nodes are added by hand."""

    def _initialize_tree(self):
        """Start without nodes."""

    def apply_explicit_constraint(self):
        super().apply_explicit_constraint()

    def apply_offsets(self):
        super().apply_offsets()

    def apply_bounds(self):
        super().apply_bounds()

    def apply_implicit_constraints(self):
        super().apply_implicit_constraints()


@pytest.fixture
def unbounded_tree():
    """Return a tree of two leaves, (a, b) and a + b, without bounds."""
    tree = SimpleLinearTree(name='Test Tree', root_node_name='Root')
    leaves = [
        LinearLeafNode(dof=2, name='leaf1'),
        LinearLeafNode(dof=1, name='leaf2'),
    ]
    constraint = LinearConstraintNode(
        dof=2,
        layer=DisplacementTreeLayers.User_Constraints,
        name='constraint',
        children=leaves,
        transformers=[
            AffineTransformer(weights=np.eye(2), biases=np.zeros(2)),
            AffineTransformer(weights=np.ones((1, 2)), biases=np.zeros(1)),
        ],
    )
    tree.nodes.extend([*leaves, constraint])
    return tree


@pytest.fixture
def bounded_tree(unbounded_tree):
    """Return the same tree, with a in [-1, 1] and b in [-2, 2]."""
    (constraint,) = unbounded_tree.roots
    bounds = ImplicitLinearConstraintNode(
        child=constraint,
        name='bounds',
        child_zonotope=Zonotope(
            basis=np.eye(2), ranges=np.array([[-1, -2], [1, 2]])
        ),
    )
    unbounded_tree.nodes.append(bounds)
    return unbounded_tree


def test_linear_tree_finalize(bounded_tree):
    assert not bounded_tree.finalized
    bounded_tree.finalize_tree()
    assert bounded_tree.finalized
    assert bounded_tree.roots == [bounded_tree.root]
    assert bounded_tree.root.name == '(2) Root'
    assert bounded_tree.root.dof == 2


def test_linear_tree_collapsed_transformer(bounded_tree):
    """The unit square of root parameters covers the bounds of the leaves."""
    bounded_tree.finalize_tree()
    transformer = bounded_tree.collapsed_transformer()
    leaf_values = np.array(
        [transformer(np.array(x)) for x in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    )
    a, b, a_plus_b = leaf_values.T
    assert a_plus_b == pytest.approx(a + b)
    corners = {(round(x, 10), round(y, 10)) for x, y in zip(a, b)}
    assert corners == {(-1, -2), (-1, 2), (1, -2), (1, 2)}


def test_linear_tree_finalize_fails_without_nodes():
    tree = SimpleLinearTree(name='Test Tree', root_node_name='Root')
    with pytest.raises(ValueError, match='Cannot finalize an empty tree'):
        tree.finalize_tree()


def test_linear_tree_finalize_fails_without_bounds(unbounded_tree):
    with pytest.raises(ValueError, match='Implicit constraints have not'):
        unbounded_tree.finalize_tree()


def test_linear_tree_finalize_fails_twice(bounded_tree):
    bounded_tree.finalize_tree()
    with pytest.raises(ValueError, match='already been created'):
        bounded_tree.finalize_tree()
