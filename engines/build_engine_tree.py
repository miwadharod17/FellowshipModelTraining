import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import os
import numpy as np
import tensorflow as tf

from common.tree_pack import tree_to_arrays
from common.packs import write_pack


MAX_FEATURES = 10
MAX_NODES = 8191
MAX_CLASSES = 2

BATCH_SIZES = [1, 2500]


def build_tflite_function(batch):
    """
    Build a generic single-tree inference engine.

    All inputs and outputs use float32.
    Integer-like arrays are converted internally.
    """

    @tf.function(input_signature=[
        tf.TensorSpec([batch, MAX_FEATURES], tf.float32, name="x"),

        tf.TensorSpec([MAX_NODES], tf.float32, name="feature"),
        tf.TensorSpec([MAX_NODES], tf.float32, name="threshold"),
        tf.TensorSpec([MAX_NODES], tf.float32, name="left"),
        tf.TensorSpec([MAX_NODES], tf.float32, name="right"),

        tf.TensorSpec(
            [MAX_NODES, MAX_CLASSES],
            tf.float32,
            name="class_distribution"
        ),

        tf.TensorSpec([MAX_NODES], tf.float32, name="depth"),
        tf.TensorSpec([MAX_NODES], tf.float32, name="effective_alpha"),

        tf.TensorSpec([], tf.float32, name="node_count"),
        tf.TensorSpec([], tf.float32, name="depth_limit"),
        tf.TensorSpec([], tf.float32, name="alpha_limit"),
    ])
    def predict(
        x,
        feature,
        threshold,
        left,
        right,
        class_distribution,
        depth,
        effective_alpha,
        node_count,
        depth_limit,
        alpha_limit
    ):

        # Convert index arrays inside the graph.
        feature_idx = tf.cast(feature, tf.int32)
        left_idx = tf.cast(left, tf.int32)
        right_idx = tf.cast(right, tf.int32)
        node_count_int = tf.cast(node_count, tf.int32)

        # Start every sample at the root.
        node = tf.zeros([batch], dtype=tf.int32)

        def condition(node):
            left_child = tf.gather(left_idx, node)
            node_depth = tf.gather(depth, node)
            node_alpha = tf.gather(effective_alpha, node)

            is_internal = left_child >= 0

            reached_depth_limit = (
                node_depth >= depth_limit
            )

            is_pruned = tf.logical_and(
                node_alpha >= 0.0,
                node_alpha <= alpha_limit
            )

            active = tf.logical_and(
                is_internal,
                tf.logical_not(
                    tf.logical_or(
                        reached_depth_limit,
                        is_pruned
                    )
                )
            )

            return tf.reduce_any(active)

        def body(node):
            left_child = tf.gather(left_idx, node)
            right_child = tf.gather(right_idx, node)

            node_depth = tf.gather(depth, node)
            node_alpha = tf.gather(effective_alpha, node)

            is_internal = left_child >= 0

            reached_depth_limit = (
                node_depth >= depth_limit
            )

            is_pruned = tf.logical_and(
                node_alpha >= 0.0,
                node_alpha <= alpha_limit
            )

            active = tf.logical_and(
                is_internal,
                tf.logical_not(
                    tf.logical_or(
                        reached_depth_limit,
                        is_pruned
                    )
                )
            )

            # Safely gather feature values.
            feature_id = tf.gather(feature_idx, node)
            feature_id = tf.maximum(feature_id, 0)

            feature_value = tf.gather(
                x,
                feature_id,
                axis=1,
                batch_dims=1
            )

            node_threshold = tf.gather(
                threshold, node
            )

            go_left = feature_value <= node_threshold

            next_node = tf.where(
                go_left,
                left_child,
                right_child
            )

            # Samples that reached a leaf or a stopping
            # condition remain at their current node.
            node = tf.where(active, next_node, node)

            return node

        node, = tf.while_loop(
            condition,
            body,
            [node],
            maximum_iterations=MAX_NODES
        )

        # Read values at the final nodes.
        counts = tf.gather(
            class_distribution,
            node
        )

        # Existing classification output.
        totals = tf.reduce_sum(
            counts,
            axis=1,
            keepdims=True
        )

        probabilities = tf.math.divide_no_nan(
            counts,
            totals
        )

        # New regression output: raw prediction from channel 0.
        leaf_values = counts[:, 0]

        return {
            "probabilities": probabilities,
            "leaf_values": leaf_values
        }

    return predict


def pad_tree_arrays(arrays, meta):
    """
    Convert common/tree_pack.py output into the
    fixed-size input format required by the engine.
    """

    node_count = int(meta["node_count"])

    if node_count > MAX_NODES:
        raise ValueError(
            f"Tree has {node_count} nodes; "
            f"maximum supported is {MAX_NODES}."
        )

    classes = len(meta["classes"])

    if classes != MAX_CLASSES:
        raise ValueError(
            f"Expected {MAX_CLASSES} classes, "
            f"got {classes}."
        )

    result = {}

    for name in [
        "feature",
        "threshold",
        "left",
        "right",
        "depth",
        "effective_alpha"
    ]:
        result[name] = np.asarray(
            arrays[name], dtype=np.float32
        )

        if result[name].shape != (MAX_NODES,):
            raise ValueError(
                f"{name} must have shape ({MAX_NODES},), "
                f"got {result[name].shape}"
            )

    result["class_distribution"] = np.asarray(
        arrays["class_distribution"],
        dtype=np.float32
    )

    if result["class_distribution"].shape != (
        MAX_NODES, MAX_CLASSES
    ):
        raise ValueError(
            "class_distribution has an unexpected shape: "
            f"{result['class_distribution'].shape}"
        )

    result["node_count"] = np.array(
        node_count, dtype=np.float32
    )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Build generic single-tree TFLite engines"
    )

    parser.add_argument(
        "pickle_path",
        help="Path to a fitted sklearn decision tree pickle"
    )

    parser.add_argument(
        "--pack-name",
        default="test_tree",
        help="Output pack name"
    )

    args = parser.parse_args()

    with open(args.pickle_path, "rb") as f:
        tree = __import__("pickle").load(f)

    if not hasattr(tree, "tree_"):
        raise TypeError(
            "Expected a fitted sklearn decision tree."
        )

    if tree.n_features_in_ > MAX_FEATURES:
        raise ValueError(
            f"Tree uses {tree.n_features_in_} features; "
            f"maximum supported is {MAX_FEATURES}."
        )

    if len(tree.classes_) != MAX_CLASSES:
        raise ValueError(
            f"Expected a binary classifier; "
            f"got {len(tree.classes_)} classes."
        )

    # Extract using the shared tree pack implementation.
    arrays, meta = tree_to_arrays(
        tree,
        max_nodes=MAX_NODES
    )

    packed_arrays = pad_tree_arrays(arrays, meta)

    base_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )

    pack_prefix = os.path.join(
        base_dir, "out", "packs", args.pack_name
    )

    model_dir = os.path.join(
        base_dir, "out", "models"
    )

    os.makedirs(model_dir, exist_ok=True)

    # Save the learned tree separately from the engine.
    write_pack(
        pack_prefix,
        packed_arrays,
        meta=meta
    )

    print(f"Tree pack written: {pack_prefix}")
    print(f"Original nodes: {meta['node_count']}")
    print(f"Original features: {tree.n_features_in_}")

    # Build both required batch sizes.
    for batch in BATCH_SIZES:
        fn = build_tflite_function(batch)

        concrete = fn.get_concrete_function()

        converter = (
            tf.lite.TFLiteConverter
            .from_concrete_functions([concrete])
        )

        tflite_model = converter.convert()

        output_path = os.path.join(
            model_dir,
            f"engine_tree_b{batch}.tflite"
        )

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        print(f"Engine written: {output_path}")


if __name__ == "__main__":
    main()