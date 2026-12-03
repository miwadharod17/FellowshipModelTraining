
import numpy as np

from common.packs import write_pack, read_pack


# Sample arrays resembling a Decision Tree pack
arrays = {
    "feature": np.array([0, 1, -2], dtype=np.int32),
    "threshold": np.array([0.5, 1.2, 0.0]),
    "left": np.array([1, -1, -1], dtype=np.int32),
    "right": np.array([2, -1, -1], dtype=np.int32),
    "class_distribution": np.array([
        [10, 10],
        [8, 2],
        [2, 8],
    ]),
}

meta = {
    "experiment": "ml1",
    "dataset": "moons_main",
    "criterion": "gini",
    "max_depth": 12,
    "seed": 42,
}

# Write pack
write_pack(
    "out/packs/test_tree_pack",
    arrays,
    meta,
)

# Read pack
loaded_arrays, loaded_meta = read_pack(
    "out/packs/test_tree_pack"
)

# Validate
for name, original in arrays.items():
    expected = np.asarray(original, dtype=np.float32)

    assert np.array_equal(
        loaded_arrays[name],
        expected,
    ), f"Mismatch in array: {name}"

    assert loaded_arrays[name].dtype == np.float32

assert loaded_meta == meta

print("Pack write/read test passed!")
print("Arrays:", list(loaded_arrays.keys()))
print("Metadata:", loaded_meta)
