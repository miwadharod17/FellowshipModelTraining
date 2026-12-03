
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from common.data import moons_main, load_train_test_split
from common.tree_pack import tree_to_arrays, write_tree_pack
from common.packs import read_pack


# Load the shared dataset and saved split.
X, y = moons_main()
X_train, X_test, y_train, y_test = load_train_test_split(
    "moons_main", X, y
)

# Train a depth-12 decision tree.
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=12,
    min_samples_leaf=1,
    random_state=42,
)
model.fit(X_train, y_train)

# Convert to fixed-size arrays.
arrays, meta = tree_to_arrays(model)

assert meta["node_count"] == model.tree_.node_count
assert meta["max_nodes"] == 8191

n = meta["node_count"]

# Check node structure.
assert np.all(arrays["feature"][n:] == 0)
assert np.all(arrays["threshold"][n:] == 0)
assert np.all(arrays["sample_count"][n:] == 0)

for i in range(n):
    if model.tree_.children_left[i] == -1:
        assert arrays["left"][i] == -1
        assert arrays["right"][i] == -1
    else:
        assert arrays["left"][i] >= 0
        assert arrays["right"][i] >= 0

# Check class counts against sklearn's weighted node counts.
np.testing.assert_allclose(
    arrays["class_distribution"][:n].sum(axis=1),
    model.tree_.weighted_n_node_samples,
    rtol=1e-5,
    atol=1e-5,
)

# Write and read the pack.
prefix = "out/packs/test_tree"
write_tree_pack(model, prefix)

loaded_arrays, loaded_meta = read_pack(prefix)

for name in arrays:
    np.testing.assert_array_equal(
        arrays[name],
        loaded_arrays[name],
    )

assert loaded_meta["node_count"] == meta["node_count"]

print("Tree pack test passed!")
print("Nodes:", meta["node_count"])
print("Depth:", meta["max_depth"])
print("Classes:", meta["classes"])
print("Training accuracy:", model.score(X_train, y_train))
print("Test accuracy:", model.score(X_test, y_test))
print("Pack written to:", prefix + ".bin and .json")
