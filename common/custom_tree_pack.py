
from pathlib import Path

import numpy as np

from common.packs import write_pack
from common.tree_pack import DEFAULT_MAX_NODES


def compute_effective_alphas(nodes):
    """
    Compute weakest-link pruning alpha for every internal node.

    Uses the same weighted-impurity risk definition as tree_pack.py.
    """
    n_nodes = len(nodes)
    effective_alpha = np.full(n_nodes, -1.0, dtype=np.float32)
    collapsed = np.zeros(n_nodes, dtype=bool)

    total_samples = float(nodes[0]["sample_count"])

    if total_samples <= 0:
        raise ValueError("Root node has no samples.")

    risk = np.array([
        node["impurity"] * node["sample_count"] / total_samples
        for node in nodes
    ], dtype=np.float64)

    def active_subtree(node_id):
        node = nodes[node_id]

        if collapsed[node_id] or node["feature"] == -1:
            return 1, risk[node_id], []

        left_id = node["left"]
        right_id = node["right"]

        left_leaves, left_risk, left_candidates = (
            active_subtree(left_id)
        )
        right_leaves, right_risk, right_candidates = (
            active_subtree(right_id)
        )

        leaf_count = left_leaves + right_leaves
        subtree_risk = left_risk + right_risk

        alpha = (
            risk[node_id] - subtree_risk
        ) / (leaf_count - 1)

        alpha = max(0.0, float(alpha))

        candidates = (
            left_candidates
            + right_candidates
            + [(node_id, alpha)]
        )

        return leaf_count, subtree_risk, candidates

    def node_depth(node_id):
        return nodes[node_id]["depth"]

    while True:
        _, _, candidates = active_subtree(0)

        if not candidates:
            break

        minimum_alpha = min(
            alpha for _, alpha in candidates
        )

        candidates.sort(
            key=lambda item: (
                node_depth(item[0]),
                item[0],
            )
        )

        pruned = False

        for node_id, alpha in candidates:
            if not np.isclose(
                alpha,
                minimum_alpha,
                rtol=1e-7,
                atol=1e-12,
            ):
                continue

            if collapsed[node_id]:
                continue

            effective_alpha[node_id] = minimum_alpha
            collapsed[node_id] = True
            pruned = True

        if not pruned:
            break

    return effective_alpha


def custom_tree_to_arrays(
    estimator,
    max_nodes=DEFAULT_MAX_NODES,
):
    if not estimator.nodes:
        raise ValueError("Tree has not been fitted.")

    nodes = estimator.nodes
    n_nodes = len(nodes)
    n_classes = len(estimator.classes_)

    if n_nodes > max_nodes:
        raise ValueError(
            f"Tree has {n_nodes} nodes, capacity is {max_nodes}."
        )

    feature = np.full(max_nodes, -2, dtype=np.float32)
    threshold = np.zeros(max_nodes, dtype=np.float32)
    left = np.full(max_nodes, -1, dtype=np.float32)
    right = np.full(max_nodes, -1, dtype=np.float32)
    depth = np.zeros(max_nodes, dtype=np.float32)
    sample_count = np.zeros(max_nodes, dtype=np.float32)

    class_distribution = np.zeros(
        (max_nodes, n_classes),
        dtype=np.float32,
    )

    for i, node in enumerate(nodes):
        feature[i] = node["feature"]
        threshold[i] = node["threshold"]
        left[i] = node["left"]
        right[i] = node["right"]
        depth[i] = node["depth"]
        sample_count[i] = node["sample_count"]
        class_distribution[i] = node["class_counts"]

    effective_alpha = np.full(
        max_nodes,
        -1.0,
        dtype=np.float32,
    )

    effective_alpha[:n_nodes] = compute_effective_alphas(
        nodes
    )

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
        "max_depth": max(
            node["depth"] for node in nodes
        ),
        "criterion": estimator.criterion,
        "pruning_method": "weakest_link",
    }

    return arrays, meta


def write_custom_tree_pack(
    estimator,
    prefix,
    max_nodes=DEFAULT_MAX_NODES,
    extra_meta=None,
):
    arrays, meta = custom_tree_to_arrays(
        estimator,
        max_nodes=max_nodes,
    )

    if extra_meta:
        meta.update(extra_meta)

    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    write_pack(str(prefix), arrays, meta)

    return arrays, meta