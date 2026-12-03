
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from common.packs import write_pack


DEFAULT_MAX_NODES = 8191  # Maximum nodes in a full binary tree of depth 12


def _compute_effective_alphas(tree):
    """
    Compute weakest-link pruning alpha for each node.

    An internal node receives the alpha at which it is pruned.
    Original leaves and nodes hidden by an earlier pruning step
    retain -1.
    """
    n_nodes = tree.node_count
    left = tree.children_left
    right = tree.children_right

    total_weight = float(tree.weighted_n_node_samples[0])
    if total_weight <= 0:
        raise ValueError("Tree root has zero total sample weight.")

    # Weighted impurity contribution of each node.
    risk = (
        tree.impurity.astype(np.float64)
        * tree.weighted_n_node_samples.astype(np.float64)
        / total_weight
    )

    effective_alpha = np.full(n_nodes, -1.0, dtype=np.float32)
    collapsed = np.zeros(n_nodes, dtype=bool)

    def get_active_nodes_and_alphas(node):
        """Return active internal nodes and their current weakest-link alphas."""
        if collapsed[node] or left[node] == -1:
            return 1, risk[node], []

        leaves_l, risk_l, candidates_l = get_active_nodes_and_alphas(
            left[node]
        )
        leaves_r, risk_r, candidates_r = get_active_nodes_and_alphas(
            right[node]
        )

        leaf_count = leaves_l + leaves_r
        subtree_risk = risk_l + risk_r

        alpha = (risk[node] - subtree_risk) / (leaf_count - 1)
        alpha = max(0.0, float(alpha))

        candidates = candidates_l + candidates_r + [(node, alpha)]
        return leaf_count, subtree_risk, candidates

    while True:
        _, _, candidates = get_active_nodes_and_alphas(0)

        if not candidates:
            break

        minimum_alpha = min(alpha for _, alpha in candidates)

        # Prune all weakest-link nodes at this alpha.
        # Shallow nodes are handled first to avoid pruning descendants
        # of a node that is already being collapsed.
        candidates.sort(
            key=lambda item: (
                _node_depth(item[0], left, right),
                item[0],
            )
        )

        pruned_any = False

        for node, alpha in candidates:
            if not np.isclose(alpha, minimum_alpha, rtol=1e-7, atol=1e-12):
                continue

            if collapsed[node]:
                continue

            effective_alpha[node] = np.float32(minimum_alpha)
            collapsed[node] = True
            pruned_any = True

        if not pruned_any:
            break

    return effective_alpha


def _node_depth(node, left, right):
    """Compute a node's depth by walking from the root."""
    stack = [(0, 0)]

    while stack:
        current, depth = stack.pop()

        if current == node:
            return depth

        if left[current] != -1:
            stack.append((int(left[current]), depth + 1))
            stack.append((int(right[current]), depth + 1))

    raise ValueError(f"Node {node} is not reachable from the root.")


def tree_to_arrays(
    estimator: DecisionTreeClassifier,
    max_nodes: int = DEFAULT_MAX_NODES,
):
    """
    Convert a fitted sklearn DecisionTreeClassifier into padded arrays.

    All returned arrays are float32. Integer-like arrays are converted
    back to integer indices inside the inference engine.
    """
    if not isinstance(estimator, DecisionTreeClassifier):
        raise TypeError("Expected a fitted DecisionTreeClassifier.")

    if not hasattr(estimator, "tree_"):
        raise ValueError("The decision tree has not been fitted.")

    if max_nodes <= 0:
        raise ValueError("max_nodes must be positive.")

    tree = estimator.tree_
    n_nodes = int(tree.node_count)
    n_classes = int(estimator.n_classes_)

    if n_nodes > max_nodes:
        raise ValueError(
            f"Tree has {n_nodes} nodes, but pack capacity is "
            f"{max_nodes}. Increase max_nodes; the tree will not be truncated."
        )

    feature = np.zeros(max_nodes, dtype=np.float32)
    threshold = np.zeros(max_nodes, dtype=np.float32)
    left = np.zeros(max_nodes, dtype=np.float32)
    right = np.zeros(max_nodes, dtype=np.float32)
    depth = np.zeros(max_nodes, dtype=np.float32)
    sample_count = np.zeros(max_nodes, dtype=np.float32)
    class_distribution = np.zeros(
        (max_nodes, n_classes), dtype=np.float32
    )

    # Copy tree structure.
    feature[:n_nodes] = tree.feature.astype(np.float32)
    threshold[:n_nodes] = tree.threshold.astype(np.float32)
    left[:n_nodes] = tree.children_left.astype(np.float32)
    right[:n_nodes] = tree.children_right.astype(np.float32)

    # Compute node depths.
    stack = [(0, 0)]
    while stack:
        node, node_depth = stack.pop()
        depth[node] = node_depth

        if tree.children_left[node] != -1:
            stack.append((int(tree.children_left[node]), node_depth + 1))
            stack.append((int(tree.children_right[node]), node_depth + 1))

    sample_count[:n_nodes] = tree.n_node_samples.astype(np.float32)

    # sklearn stores class values as proportions in current versions.
    # Multiply by weighted node sample count to recover class counts.
    values = np.asarray(tree.value[:, 0, :], dtype=np.float64)
    weighted_counts = np.asarray(
        tree.weighted_n_node_samples, dtype=np.float64
    )

    class_counts = values * weighted_counts[:, None]
    class_distribution[:n_nodes] = class_counts.astype(np.float32)

    effective_alpha = np.full(max_nodes, -1.0, dtype=np.float32)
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
        "n_classes": n_classes,
        "classes": estimator.classes_.tolist(),
        "max_depth": int(tree.max_depth),
        "pruning_method": "weakest_link",
    }

    return arrays, meta


def write_tree_pack(
    estimator: DecisionTreeClassifier,
    prefix,
    max_nodes: int = DEFAULT_MAX_NODES,
    extra_meta=None,
):
    """Convert a fitted tree and write its .bin and .json pack."""
    arrays, meta = tree_to_arrays(estimator, max_nodes=max_nodes)

    if extra_meta:
        meta.update(extra_meta)

    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    write_pack(str(prefix), arrays, meta)

    return arrays, meta
