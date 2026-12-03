
import numpy as np
import tensorflow as tf

from common.custom_tree import CustomDecisionTree
from common.data import moons_main, load_train_test_split
from common.packs import read_pack


# --------------------------------------------------
# 1. Train the custom tree
# --------------------------------------------------

X, y = moons_main()
X_train, X_test, y_train, y_test = load_train_test_split(
    "moons", X, y
)

model = CustomDecisionTree(
    criterion="entropy",
    max_depth=12,
    min_samples_leaf=1,
).fit(X_train, y_train)

print("Custom tree nodes:", len(model.nodes))
print("Custom tree depth:", max(n["depth"] for n in model.nodes))


# --------------------------------------------------
# 2. Load the custom tree pack
# --------------------------------------------------

arrays, meta = read_pack("out/packs/ml1_entropy_test")

assert meta["node_count"] == len(model.nodes)

print("Pack loaded:", meta["node_count"], "nodes")


# --------------------------------------------------
# 3. Prepare test inputs
# --------------------------------------------------

# Engine expects 10 features.
X_padded = np.zeros((len(X_test), 10), dtype=np.float32)
X_padded[:, :X_test.shape[1]] = X_test.astype(np.float32)

BATCH_SIZE = 2500

X_batch = np.zeros((BATCH_SIZE, 10), dtype=np.float32)
X_batch[:len(X_test)] = X_padded


# --------------------------------------------------
# 4. Load TFLite engine
# --------------------------------------------------

interpreter = tf.lite.Interpreter(
    model_path="out/models/engine_tree_b2500.tflite"
)
interpreter.allocate_tensors()

inputs = interpreter.get_input_details()
outputs = interpreter.get_output_details()

input_map = {
    item["name"].split(":")[0].split("/")[-1]: item
    for item in inputs
}

values = {
    "x": X_batch,
    **arrays,
    "node_count": np.array(meta["node_count"], dtype=np.float32),
    "depth_limit": np.array(12, dtype=np.float32),
    "alpha_limit": np.array(-1, dtype=np.float32),
}


def invoke_engine(depth_limit=12, alpha_limit=-1):
    values["depth_limit"] = np.array(
        depth_limit, dtype=np.float32
    )
    values["alpha_limit"] = np.array(
        alpha_limit, dtype=np.float32
    )

    for name, tensor in input_map.items():
        if name not in values:
            raise KeyError(f"Missing engine input: {name}")

        value = np.asarray(
            values[name],
            dtype=tensor["dtype"],
        )

        interpreter.set_tensor(tensor["index"], value)

    interpreter.invoke()

    probabilities = None

    for output in interpreter.get_output_details():
        result = interpreter.get_tensor(output["index"])

        if result.shape == (2500, 2):
            probabilities = result
            break

    assert probabilities is not None, "Probability output not found"

    return np.argmax(probabilities[:len(X_test)], axis=1)


# --------------------------------------------------
# 5. Reference prediction with depth and alpha limits
# --------------------------------------------------

def reference_predict(X, depth_limit=12, alpha_limit=-1):
    predictions = []

    for sample in X:
        node_id = 0

        while True:
            node = model.nodes[node_id]

            is_leaf = node["feature"] == -1

            if is_leaf:
                break

            if node["depth"] >= depth_limit:
                break

            alpha = arrays["effective_alpha"][node_id]

            if (
                alpha_limit >= 0
                and alpha >= 0
                and alpha <= alpha_limit
            ):
                break

            if sample[node["feature"]] <= node["threshold"]:
                node_id = node["left"]
            else:
                node_id = node["right"]

        node = model.nodes[node_id]
        class_index = np.argmax(node["class_counts"])

        predictions.append(model.classes_[class_index])

    return np.asarray(predictions)


# --------------------------------------------------
# 6. Full prediction parity
# --------------------------------------------------

actual = invoke_engine(depth_limit=12, alpha_limit=-1)
expected = model.predict(X_test)

agreement = np.mean(actual == expected) * 100

print("\nFull prediction parity:")
print(f"Custom accuracy: {np.mean(expected == y_test):.4f}")
print(f"TFLite accuracy: {np.mean(actual == y_test):.4f}")
print(f"Label agreement: {agreement:.2f}%")

assert agreement == 100, "Full prediction parity failed!"


# --------------------------------------------------
# 7. Depth-limit parity
# --------------------------------------------------

print("\nDepth-limit parity:")

for limit in [1, 2, 3, 5, 12]:
    actual = invoke_engine(
        depth_limit=limit,
        alpha_limit=-1,
    )

    expected = reference_predict(
        X_test,
        depth_limit=limit,
    )

    agreement = np.mean(actual == expected) * 100

    print(f"Depth {limit}: {agreement:.2f}%")

    assert agreement == 100, (
        f"Depth parity failed at depth {limit}"
    )


# --------------------------------------------------
# 8. Alpha-limit parity
# --------------------------------------------------

valid_alphas = arrays["effective_alpha"]
valid_alphas = np.unique(
    valid_alphas[valid_alphas >= 0]
)

alpha_thresholds = [-1.0]

if len(valid_alphas):
    alpha_thresholds.extend(valid_alphas.tolist())

print("\nAlpha-limit parity:")

for limit in alpha_thresholds:
    actual = invoke_engine(
        depth_limit=12,
        alpha_limit=float(limit),
    )

    expected = reference_predict(
        X_test,
        depth_limit=12,
        alpha_limit=float(limit),
    )

    agreement = np.mean(actual == expected) * 100

    print(f"Alpha {limit:.8f}: {agreement:.2f}%")

    assert agreement == 100, (
        f"Alpha parity failed at {limit}"
    )


print("\nALL CUSTOM TREE ENGINE TESTS PASSED")