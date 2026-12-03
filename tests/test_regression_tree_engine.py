
import numpy as np
import tensorflow as tf

from sklearn.tree import DecisionTreeRegressor

from common.data import moons_main, load_train_test_split
from common.regression_tree_pack import regression_tree_to_arrays
from engines.build_engine_tree import MAX_FEATURES, MAX_NODES


# 1. Load the shared dataset split.
X, y = moons_main()
X_train, X_test, y_train, y_test = load_train_test_split(
    "moons_main", X, y
)

# 2. Train a depth-3 regression tree.
target = X_train[:, 0] ** 2 + 0.5 * X_train[:, 1]

model = DecisionTreeRegressor(max_depth=3, random_state=42)
model.fit(X_train, target)

arrays, meta = regression_tree_to_arrays(model, max_nodes=15)

# 3. Pad arrays to E2's fixed input dimensions.
def pad_1d(values, fill=0):
    result = np.full(MAX_NODES, fill, dtype=np.float32)
    result[:len(values)] = values
    return result


feature = pad_1d(arrays["feature"])
threshold = pad_1d(arrays["threshold"])
left = pad_1d(arrays["left"])
right = pad_1d(arrays["right"])
depth = pad_1d(arrays["depth"])
effective_alpha = pad_1d(arrays["effective_alpha"], fill=-1)

class_distribution = np.zeros(
    (MAX_NODES, 2), dtype=np.float32
)
class_distribution[:15] = arrays["class_distribution"]

# 4. Prepare test inputs.
X_test_padded = np.zeros(
    (2500, MAX_FEATURES), dtype=np.float32
)

n_features = X_test.shape[1]

X_test_padded[:len(X_test), :n_features] = X_test

# 5. Load TFLite engine.
interpreter = tf.lite.Interpreter(
    model_path="out/models/engine_tree_b2500.tflite"
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input tensors:")
for detail in input_details:
    print(detail["name"], detail["shape"])

print("\nOutput tensors:")
for detail in output_details:
    print(detail["name"], detail["shape"])

# 6. Map inputs by tensor name.
input_values = {
    "x": X_test_padded,
    "feature": feature,
    "threshold": threshold,
    "left": left,
    "right": right,
    "class_distribution": class_distribution,
    "depth": depth,
    "effective_alpha": effective_alpha,
    "node_count": np.array(meta["node_count"], dtype=np.float32),
    "depth_limit": np.array(12, dtype=np.float32),
    "alpha_limit": np.array(-1, dtype=np.float32),
}

for detail in input_details:
    name = detail["name"].split(":")[0].split("/")[-1]
    if name not in input_values:
        raise KeyError(f"Unrecognized input tensor: {detail['name']}")

    interpreter.set_tensor(
        detail["index"],
        np.asarray(input_values[name], dtype=np.float32)
    )

interpreter.invoke()

# 7. Identify outputs by shape.
outputs = {}

for detail in output_details:
    value = interpreter.get_tensor(detail["index"])

    if tuple(value.shape) == (2500,):
        outputs["leaf_values"] = value
    elif tuple(value.shape) == (2500, 2):
        outputs["probabilities"] = value

assert "leaf_values" in outputs
assert "probabilities" in outputs

actual = outputs["leaf_values"][:len(X_test)]
expected = model.predict(X_test)

max_error = np.max(np.abs(expected - actual))

print("\nRegression parity:")
print("Maximum prediction error:", max_error)

assert np.allclose(expected, actual, atol=1e-4, rtol=1e-4)

print("REGRESSION ENGINE PARITY PASSED")
