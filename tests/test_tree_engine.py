
import numpy as np
import pickle
import tensorflow as tf

from common.packs import read_pack


# --------------------------------------------------
# 1. Load original sklearn tree
# --------------------------------------------------

with open("train/tree.pkl", "rb") as f:
    model = pickle.load(f)

rng = np.random.default_rng(42)
X = rng.normal(size=(20, 4)).astype(np.float32)

X_padded = np.zeros((20, 10), dtype=np.float32)
X_padded[:, :4] = X


# --------------------------------------------------
# 2. Load TFLite model
# --------------------------------------------------

interpreter = tf.lite.Interpreter(
    model_path="out/models/engine_tree_b2500.tflite"
)
interpreter.allocate_tensors()

inputs = interpreter.get_input_details()
outputs = interpreter.get_output_details()

print("Engine inputs:")
for item in inputs:
    print(item["name"], item["shape"], item["dtype"])

print("\nEngine outputs:")
for item in outputs:
    print(item["name"], item["shape"], item["dtype"])


# Identify outputs by shape, not output index.
probability_output = None
leaf_value_output = None

for item in outputs:
    shape = tuple(item["shape"])

    if shape == (2500, 2):
        probability_output = item
    elif shape == (2500,):
        leaf_value_output = item

assert probability_output is not None, "Probability output not found"
assert leaf_value_output is not None, "Leaf-value output not found"


def get_probabilities():
    return interpreter.get_tensor(probability_output["index"])


def get_leaf_values():
    return interpreter.get_tensor(leaf_value_output["index"])


# --------------------------------------------------
# 3. Inspect original tree
# --------------------------------------------------

tree = model.tree_

print("\nTree depth inspection:")
print("Maximum tree depth:", tree.max_depth)

node_depths = tree.compute_node_depths()

for node in range(min(15, tree.node_count)):
    print(
        f"Node {node}: "
        f"depth={node_depths[node]}, "
        f"feature={tree.feature[node]}, "
        f"left={tree.children_left[node]}, "
        f"right={tree.children_right[node]}"
    )


# --------------------------------------------------
# 4. Reference prediction with depth limit
# --------------------------------------------------

def predict_with_depth_limit(model, X, depth_limit):
    tree = model.tree_
    node_depths = tree.compute_node_depths()
    predictions = []

    for sample in X:
        node = 0

        while tree.children_left[node] != tree.children_right[node]:
            engine_depth = node_depths[node] - 1

            if engine_depth >= depth_limit:
                break

            feature = tree.feature[node]
            threshold = tree.threshold[node]

            if sample[feature] <= threshold:
                node = tree.children_left[node]
            else:
                node = tree.children_right[node]

        class_index = np.argmax(tree.value[node][0])
        predictions.append(model.classes_[class_index])

    return np.asarray(predictions)


# --------------------------------------------------
# 5. Load packed tree arrays
# --------------------------------------------------

input_map = {
    item["name"].split(":")[0].split("/")[-1]: item
    for item in inputs
}

arrays, meta = read_pack("out/packs/test_tree")

values = {
    "x": X_padded,
    "feature": None,
    "threshold": None,
    "left": None,
    "right": None,
    "depth": None,
    "effective_alpha": None,
    "class_distribution": None,
    "node_count": None,
    "depth_limit": None,
    "alpha_limit": None,
}

for key in arrays:
    values[key] = arrays[key]

values["node_count"] = np.array(
    meta["node_count"], dtype=np.float32
)
values["depth_limit"] = np.array(12, dtype=np.float32)
values["alpha_limit"] = np.array(-1, dtype=np.float32)

print("\nPacked tree depths:")
print(arrays["depth"][:31])


# --------------------------------------------------
# 6. Prepare batch of 2500 samples
# --------------------------------------------------

BATCH_SIZE = 2500

X_batch = np.zeros((BATCH_SIZE, 10), dtype=np.float32)
X_batch[:20] = X_padded

values["x"] = X_batch


def set_engine_inputs():
    for name, tensor in input_map.items():
        if name in values and values[name] is not None:
            interpreter.set_tensor(
                tensor["index"],
                np.asarray(values[name], dtype=tensor["dtype"])
            )


# --------------------------------------------------
# 7. Full-depth prediction parity
# --------------------------------------------------

set_engine_inputs()
interpreter.invoke()

probabilities = get_probabilities()
leaf_values = get_leaf_values()

tflite_predictions = np.argmax(probabilities[:20], axis=1)
sklearn_predictions = model.predict(X)

print("\nOutput shapes:")
print("Probabilities:", probabilities.shape)
print("Leaf values:", leaf_values.shape)

print("Sklearn predictions: ", sklearn_predictions)
print("TFLite predictions:  ", tflite_predictions)

agreement = np.mean(
    sklearn_predictions == tflite_predictions
) * 100

print(f"Label agreement: {agreement:.2f}%")
print(
    "Batch-2500 parity:",
    "PASS" if agreement == 100 else "FAIL"
)


# --------------------------------------------------
# 8. Runtime depth-limit inspection
# --------------------------------------------------

print("\nDepth-limit validation:")

for limit in [1, 2, 3, 5, 12]:
    values["depth_limit"] = np.array(
        limit, dtype=np.float32
    )

    set_engine_inputs()
    interpreter.invoke()

    predictions = np.argmax(
        get_probabilities()[:20], axis=1
    )

    print(
        f"Depth limit {limit}: "
        f"{np.unique(predictions, return_counts=True)}"
    )


# --------------------------------------------------
# 9. Depth-limit parity
# --------------------------------------------------

print("\nDepth-limit parity:")

for limit in [1, 2, 3, 5, 12]:
    values["depth_limit"] = np.array(
        limit, dtype=np.float32
    )

    set_engine_inputs()
    interpreter.invoke()

    actual = np.argmax(
        get_probabilities()[:20], axis=1
    )

    expected = predict_with_depth_limit(
        model, X, limit
    )

    mismatches = np.where(actual != expected)[0]

    print("Mismatch indices:", mismatches.tolist())

    for i in mismatches[:5]:
        print(
            f"Sample {i}: "
            f"engine={actual[i]}, "
            f"reference={expected[i]}, "
            f"features={X[i]}"
        )

    agreement = np.mean(actual == expected) * 100

    print(
        f"Depth {limit}: "
        f"{agreement:.2f}% agreement "
        f"({'PASS' if agreement == 100 else 'FAIL'})"
    )


# --------------------------------------------------
# 10. Effective-alpha inspection
# --------------------------------------------------

print("\nEffective alpha inspection:")

valid_alphas = arrays["effective_alpha"]

valid_alphas = valid_alphas[
    (valid_alphas >= 0) &
    (valid_alphas < 1e10)
]

print("Number of valid alpha values:", len(valid_alphas))
print("Unique alpha values:", np.unique(valid_alphas))


# --------------------------------------------------
# 11. Reference prediction with alpha limit
# --------------------------------------------------

def predict_with_alpha_limit(
    model, X, effective_alpha, alpha_limit
):
    tree = model.tree_
    predictions = []

    for sample in X:
        node = 0

        while tree.children_left[node] != tree.children_right[node]:
            alpha = effective_alpha[node]

            if 0 <= alpha <= alpha_limit:
                break

            feature = tree.feature[node]
            threshold = tree.threshold[node]

            if sample[feature] <= threshold:
                node = tree.children_left[node]
            else:
                node = tree.children_right[node]

        class_index = np.argmax(tree.value[node][0])
        predictions.append(model.classes_[class_index])

    return np.asarray(predictions)


# --------------------------------------------------
# 12. Pruning-alpha parity
# --------------------------------------------------

print("\nPruning-alpha parity:")

alpha_thresholds = [
    -1.0,
    0.00492537,
    0.0075,
    0.00947368,
    0.0135,
    0.02285240,
    0.03248120,
    0.03735627,
    0.15097645
]

for alpha_limit in alpha_thresholds:
    values["alpha_limit"] = np.array(
        alpha_limit, dtype=np.float32
    )

    set_engine_inputs()
    interpreter.invoke()

    actual = np.argmax(
        get_probabilities()[:20], axis=1
    )

    expected = predict_with_alpha_limit(
        model,
        X,
        arrays["effective_alpha"],
        alpha_limit
    )

    agreement = np.mean(actual == expected) * 100

    print(
        f"Alpha {alpha_limit:.8f}: "
        f"{agreement:.2f}% agreement "
        f"({'PASS' if agreement == 100 else 'FAIL'})"
    )


print("\nTREE ENGINE TEST COMPLETED")
