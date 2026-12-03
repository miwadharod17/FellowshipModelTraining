
from pathlib import Path

import numpy as np

from common.packs import write_pack


DEFAULT_MAX_NODES = 15
DEFAULT_MAX_ROUNDS = 300
N_CLASSES = 2


def _node_depths(tree):
    """Calculate the depth of every node in a sklearn decision tree."""
    depths = np.zeros(tree.node_count, dtype=np.float32)

    stack = [(0, 0)]

    while stack:
        node, depth = stack.pop()
        depths[node] = depth

        left = tree.children_left[node]
        right = tree.children_right[node]

        if left != -1:
            stack.append((left, depth + 1))
            stack.append((right, depth + 1))

    return depths


def _allocate_tree_arrays(n_rounds, max_nodes):
    """Allocate compact arrays shared by both boosting algorithms."""
    return {
        "feature": np.full(
            (n_rounds, max_nodes), -1, dtype=np.float32
        ),
        "threshold": np.zeros(
            (n_rounds, max_nodes), dtype=np.float32
        ),
        "left": np.full(
            (n_rounds, max_nodes), -1, dtype=np.float32
        ),
        "right": np.full(
            (n_rounds, max_nodes), -1, dtype=np.float32
        ),
        "class_distribution": np.zeros(
            (n_rounds, max_nodes, N_CLASSES), dtype=np.float32
        ),
        "leaf_value": np.zeros(
            (n_rounds, max_nodes), dtype=np.float32
        ),
        "depth": np.zeros(
            (n_rounds, max_nodes), dtype=np.float32
        ),
        "sample_count": np.zeros(
            (n_rounds, max_nodes), dtype=np.float32
        ),
        "tree_node_count": np.zeros(n_rounds, dtype=np.float32),
        "tree_max_depth": np.zeros(n_rounds, dtype=np.float32),
    }


def _copy_tree_structure(tree, arrays, round_index, max_nodes):
    """Copy sklearn tree structure into one compact array row."""
    node_count = tree.node_count

    if node_count > max_nodes:
        raise ValueError(
            f"Tree has {node_count} nodes, but max_nodes={max_nodes}"
        )

    arrays["feature"][round_index, :node_count] = tree.feature
    arrays["threshold"][round_index, :node_count] = tree.threshold
    arrays["left"][round_index, :node_count] = tree.children_left
    arrays["right"][round_index, :node_count] = tree.children_right

    depths = _node_depths(tree)
    arrays["depth"][round_index, :node_count] = depths

    arrays["sample_count"][round_index, :node_count] = (
        tree.weighted_n_node_samples
    )

    arrays["tree_node_count"][round_index] = node_count
    arrays["tree_max_depth"][round_index] = depths.max()



def gradient_boosting_to_arrays(
    model,
    max_nodes=DEFAULT_MAX_NODES,
    n_rounds=None,
):
    """
    Convert a fitted binary sklearn GradientBoostingClassifier.

    Only the first n_rounds trees are serialized. If n_rounds is
    None, all trained trees are serialized.
    """
    if len(model.classes_) != 2:
        raise ValueError("Only binary Gradient Boosting is supported.")

    estimators = model.estimators_[:, 0]
    trained_rounds = len(estimators)

    if trained_rounds == 0:
        raise ValueError("The model contains no boosting trees.")

    if n_rounds is None:
        n_rounds = trained_rounds

    if not isinstance(n_rounds, (int, np.integer)):
        raise TypeError("n_rounds must be an integer.")

    if not 1 <= n_rounds <= trained_rounds:
        raise ValueError(
            f"n_rounds must be between 1 and {trained_rounds}."
        )

    # Retain only the trees up to the selected early-stopping round.
    estimators = estimators[:n_rounds]

    arrays = _allocate_tree_arrays(n_rounds, max_nodes)

    for i, estimator in enumerate(estimators):
        tree = estimator.tree_

        _copy_tree_structure(tree, arrays, i, max_nodes)

        node_count = tree.node_count

        values = tree.value[:, 0, 0].astype(np.float32)

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Non-finite leaf values found in boosting round {i + 1}."
            )

        arrays["leaf_value"][i, :node_count] = values
        arrays["class_distribution"][i, :node_count, 0] = values

    priors = np.asarray(model.init_.class_prior_, dtype=np.float64)

    if priors.shape != (2,) or np.any(priors <= 0):
        raise ValueError("Invalid initial class priors.")

    initial_log_odds = float(np.log(priors[1] / priors[0]))
    learning_rate = float(model.learning_rate)

    arrays["tree_weight"] = np.full(
        n_rounds, learning_rate, dtype=np.float32
    )

    arrays["initial_log_odds"] = np.array(
        [initial_log_odds], dtype=np.float32
    )

    metadata = {
        "algorithm": "gradient_boosting",
        "tree_type": "regression",
        "n_rounds": n_rounds,
        "trained_rounds": trained_rounds,
        "max_estimators": DEFAULT_MAX_ROUNDS,
        "max_nodes": max_nodes,
        "n_classes": 2,
        "classes": model.classes_.tolist(),
        "learning_rate": learning_rate,
        "initial_log_odds": initial_log_odds,
        "tree_weight": learning_rate,
        "loss": model.loss,
    }

    return arrays, metadata


def adaboost_to_arrays(
    model,
    sample_weight_history,
    max_nodes=DEFAULT_MAX_NODES,
):
    """
    Convert a fitted binary sklearn AdaBoostClassifier.

    sample_weight_history must contain the sample weights at each
    round, including the initial weights.

    Expected shape: (n_rounds + 1, n_training_samples).
    """
    if len(model.classes_) != 2:
        raise ValueError("Only binary AdaBoost is supported.")

    estimators = model.estimators_
    n_rounds = len(estimators)

    if n_rounds == 0:
        raise ValueError("The model contains no boosting stumps.")

    arrays = _allocate_tree_arrays(n_rounds, max_nodes)

    for i, estimator in enumerate(estimators):
        tree = estimator.tree_

        if tree.max_depth > 1:
            raise ValueError(
                f"AdaBoost estimator {i} is not a depth-1 stump."
            )

        _copy_tree_structure(tree, arrays, i, max_nodes)

        node_count = tree.node_count

        # Convert sklearn's normalized node class values into
        # weighted class counts.
        values = tree.value[:, 0, :]
        weighted_counts = (
            values * tree.weighted_n_node_samples[:, None]
        )

        estimator_classes = np.asarray(estimator.classes_)

        for local_class_index, class_label in enumerate(estimator_classes):
            global_indices = np.where(
                model.classes_ == class_label
            )[0]

            if len(global_indices) != 1:
                raise ValueError(
                    f"Could not map class {class_label}."
                )

            global_index = int(global_indices[0])

            arrays["class_distribution"][
                i, :node_count, global_index
            ] = weighted_counts[:, local_class_index]

    estimator_weights = np.asarray(
        model.estimator_weights_[:n_rounds],
        dtype=np.float32,
    )

    estimator_errors = np.asarray(
        model.estimator_errors_[:n_rounds],
        dtype=np.float32,
    )

    history = np.asarray(sample_weight_history, dtype=np.float32)

    if history.ndim != 2:
        raise ValueError("Sample weight history must be a 2D array.")

    if history.shape[0] != n_rounds + 1:
        raise ValueError(
            "Expected one initial weight row plus one row per round. "
            f"Got {history.shape[0]} rows for {n_rounds} rounds."
        )

    if not np.all(np.isfinite(history)):
        raise ValueError("Sample weight history contains invalid values.")

    if np.any(history < 0):
        raise ValueError("Sample weights cannot be negative.")

    arrays["tree_weight"] = estimator_weights

    arrays["estimator_error"] = estimator_errors

    arrays["sample_weight_history"] = history

    metadata = {
        "algorithm": "adaboost",
        "tree_type": "classification",
        "n_rounds": n_rounds,
        "max_nodes": max_nodes,
        "n_classes": 2,
        "classes": model.classes_.tolist(),
        "n_training_samples": int(history.shape[1]),
        "sample_weight_rows": int(history.shape[0]),
    }

    return arrays, metadata



def write_gradient_boosting_pack(
    model,
    prefix,
    max_nodes=DEFAULT_MAX_NODES,
    extra_meta=None,
    n_rounds=None,
):
    arrays, metadata = gradient_boosting_to_arrays(
        model,
        max_nodes=max_nodes,
        n_rounds=n_rounds,
    )

    if extra_meta:
        metadata.update(extra_meta)

    write_pack(
        str(prefix),
        arrays,
        meta=metadata,
    )

    return arrays, metadata



def write_adaboost_pack(
    model,
    sample_weight_history,
    prefix,
    max_nodes=DEFAULT_MAX_NODES,
    extra_meta=None,
):
    arrays, metadata = adaboost_to_arrays(
        model,
        sample_weight_history,
        max_nodes=max_nodes,
    )

    if extra_meta:
        metadata.update(extra_meta)

    write_pack(
        str(prefix),
        arrays,
        meta=metadata,
    )

    return arrays, metadata
