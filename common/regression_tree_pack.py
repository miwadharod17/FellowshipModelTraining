
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from common.packs import write_pack
from common.tree_pack import (
    DEFAULT_MAX_NODES,
    _compute_effective_alphas,
)


def regression_tree_to_arrays(
    estimator: DecisionTreeRegressor,
    max_nodes: int = 15,
):
    """
    Convert a fitted sklearn DecisionTreeRegressor into fixed-size
    arrays compatible with the E2 tree engine.

    Regression predictions are stored in class_distribution[:, 0].
    The second column is reserved and remains zero.
    """

    if not isinstance(estimator, DecisionTreeRegressor):
        raise TypeError("Expected a fitted DecisionTreeRegressor.")

    if not hasattr(estimator, "tree_"):
        raise ValueError("The regression tree has not been fitted.")

    if max_nodes <= 0:
        raise ValueError("max_nodes must be positive.")

    tree = estimator.tree_
    n_nodes = int(tree.node_count)

    if n_nodes > max_nodes:
        raise ValueError(
            f"Tree has {n_nodes} nodes, but capacity is {max_nodes}."
        )

    feature = np.zeros(max_nodes, dtype=np.float32)
    threshold = np.zeros(max_nodes, dtype=np.float32)
    left = np.zeros(max_nodes, dtype=np.float32)
    right = np.zeros(max_nodes, dtype=np.float32)
    depth = np.zeros(max_nodes, dtype=np.float32)
    sample_count = np.zeros(max_nodes, dtype=np.float32)

    # Two channels preserve E2's existing class_distribution shape.
    class_distribution = np.zeros(
        (max_nodes, 2), dtype=np.float32
    )

    feature[:n_nodes] = tree.feature.astype(np.float32)
    threshold[:n_nodes] = tree.threshold.astype(np.float32)
    left[:n_nodes] = tree.children_left.astype(np.float32)
    right[:n_nodes] = tree.children_right.astype(np.float32)

    # Calculate node depths.
    stack = [(0, 0)]

    while stack:
        node, node_depth = stack.pop()
        depth[node] = node_depth

        if tree.children_left[node] != -1:
            stack.append(
                (int(tree.children_left[node]), node_depth + 1)
            )
            stack.append(
                (int(tree.children_right[node]), node_depth + 1)
            )

    sample_count[:n_nodes] = tree.n_node_samples.astype(np.float32)

    # Regression tree values are raw predictions, not class counts.
    raw_values = np.asarray(
        tree.value[:, 0, 0], dtype=np.float64
    )

    class_distribution[:n_nodes, 0] = raw_values.astype(np.float32)

    effective_alpha = np.full(
        max_nodes, -1.0, dtype=np.float32
    )
    effective_alpha[:n_nodes] = _compute_effective_alphas(tree)

    arrays = {
        "feature": feature,
        "threshold": threshold,
        "left": left,
        "right": right,
        "class_distribution": class_distribution,
        "depth": depth,
        "effective_alpha": effective_alpha,
        "sample_count": sample_count,
    }

    meta = {
        "node_count": n_nodes,
        "max_nodes": max_nodes,
        "tree_type": "regression",
        "max_depth": int(tree.max_depth),
        "pruning_method": "weakest_link",
        "prediction_channel": 0,
    }

    return arrays, meta


def write_regression_tree_pack(
    estimator: DecisionTreeRegressor,
    prefix,
    max_nodes: int = 15,
    extra_meta=None,
):
    """Write a regression tree as a .bin and .json pack."""

    arrays, meta = regression_tree_to_arrays(
        estimator,
        max_nodes=max_nodes,
    )

    if extra_meta:
        meta.update(extra_meta)

    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    write_pack(str(prefix), arrays, meta)

    return arrays, meta
