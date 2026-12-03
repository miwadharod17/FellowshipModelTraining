
import numpy as np
from sklearn.tree import DecisionTreeRegressor

from common.data import moons_main, load_train_test_split
from common.regression_tree_pack import regression_tree_to_arrays
from common.packs import write_pack, read_pack


X, y = moons_main()
X_train, X_test, y_train, y_test = load_train_test_split(
    "moons_main", X, y
)

# A small regression tree for testing the pack format.
rng = np.random.default_rng(42)
regression_target = (
    X_train[:, 0] ** 2 + 0.5 * X_train[:, 1]
)

model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42,
)
model.fit(X_train, regression_target)

arrays, meta = regression_tree_to_arrays(model)

print("Metadata:", meta)
print("Array shapes:")
for name, arr in arrays.items():
    print(name, arr.shape, arr.dtype)

# Check that every stored node prediction matches sklearn.
for node in range(meta["node_count"]):
    expected = model.tree_.value[node, 0, 0]
    actual = arrays["class_distribution"][node, 0]
    assert np.isclose(expected, actual, atol=1e-6)

# Check leaf predictions by traversing the packed tree.
def predict_from_pack(x):
    node = 0

    while arrays["left"][node] != -1:
        feature = int(arrays["feature"][node])
        threshold = arrays["threshold"][node]

        if x[feature] <= threshold:
            node = int(arrays["left"][node])
        else:
            node = int(arrays["right"][node])

    return arrays["class_distribution"][node, 0]


reference = model.predict(X_test)
actual = np.array([
    predict_from_pack(x) for x in X_test
])

print("Maximum prediction error:",
      np.max(np.abs(reference - actual)))

assert np.allclose(reference, actual, atol=1e-6)

# Test serialization.
write_pack(
    "out/packs/test_regression_tree",
    arrays,
    meta,
)

loaded_arrays, loaded_meta = read_pack(
    "out/packs/test_regression_tree"
)

for key in arrays:
    assert np.array_equal(arrays[key], loaded_arrays[key])

print("REGRESSION TREE PACK TEST PASSED")
