
from pathlib import Path

import numpy as np

from common.tree_pack import DEFAULT_MAX_NODES, tree_to_arrays
from common.packs import write_pack


MAX_TREES = 200
MAX_NODES = DEFAULT_MAX_NODES
MAX_CLASSES = 2


def forest_to_arrays(forest, max_trees=MAX_TREES, max_nodes=MAX_NODES):
    """
    Convert a trained sklearn RandomForestClassifier into fixed-size arrays.

    Each tree uses the same node representation as the E2 Tree engine.
    All arrays are float32-compatible for the pack format.
    """

    if not hasattr(forest, "estimators_"):
        raise ValueError("The Random Forest must be fitted before packing.")

    estimators = forest.estimators_
    n_trees = len(estimators)

    if n_trees > max_trees:
        raise ValueError(
            f"Forest has {n_trees} trees, exceeding capacity {max_trees}."
        )

    classes = np.asarray(forest.classes_)

    if len(classes) != MAX_CLASSES:
        raise ValueError(
            f"Expected a binary classifier, found {len(classes)} classes."
        )

    # Convert every tree using the same representation as the E2 engine.
    per_tree = []

    for index, estimator in enumerate(estimators):
        if estimator.tree_.node_count > max_nodes:
            raise ValueError(
                f"Tree {index} has {estimator.tree_.node_count} nodes; "
                f"capacity is {max_nodes}."
            )

        tree_arrays, tree_metadata = tree_to_arrays(
            estimator,
            max_nodes=max_nodes
        )

        per_tree.append(tree_arrays)

    # Determine the exact array names produced by tree_to_arrays().
    array_names = list(per_tree[0].keys())

    # Allocate fixed-size arrays for the entire forest.
    packed = {}

    for name in array_names:
        sample = np.asarray(per_tree[0][name])

        packed[name] = np.zeros(
            (max_trees,) + sample.shape,
            dtype=np.float32
        )

    # Fill actual trees; unused tree slots remain zero-padded.
    for tree_index, arrays in enumerate(per_tree):
        for name in array_names:
            packed[name][tree_index] = np.asarray(
                arrays[name],
                dtype=np.float32
            )

    # Additional information required for engine invocation.
    packed["tree_node_count"] = np.zeros(max_trees, dtype=np.float32)
    packed["tree_max_depth"] = np.zeros(max_trees, dtype=np.float32)

    for i, estimator in enumerate(estimators):
        packed["tree_node_count"][i] = estimator.tree_.node_count
        packed["tree_max_depth"][i] = estimator.tree_.max_depth

    metadata = {
        "type": "random_forest",
        "n_trees": n_trees,
        "max_trees": max_trees,
        "max_nodes": max_nodes,
        "n_classes": MAX_CLASSES,
        "classes": classes.tolist(),
        "n_features": int(forest.n_features_in_),
        "max_depth": int(forest.max_depth)
        if forest.max_depth is not None else None,
        "min_samples_leaf": int(forest.min_samples_leaf),
        "criterion": forest.criterion,
        "bootstrap": bool(forest.bootstrap),
        "tree_representation": "E2 Tree engine node arrays",
        "array_names": array_names,
    }

    return packed, metadata


def write_forest_pack(
    forest,
    prefix,
    max_trees=MAX_TREES,
    max_nodes=MAX_NODES,
    extra_meta=None
):
    """
    Convert and save a Random Forest as a .bin + .json pack.
    """

    arrays, metadata = forest_to_arrays(
        forest,
        max_trees=max_trees,
        max_nodes=max_nodes
    )

    if extra_meta:
        metadata.update(extra_meta)

    write_pack(
        prefix,
        arrays,
        meta=metadata
    )

    print(f"Forest pack saved: {prefix}")
    print(f"Trees: {metadata['n_trees']}/{max_trees}")
    print(f"Nodes per tree: {max_nodes}")
    print(f"Features: {metadata['n_features']}")

    for name, array in arrays.items():
        print(f"{name:24s} {array.shape} {array.dtype}")

    return arrays, metadata
