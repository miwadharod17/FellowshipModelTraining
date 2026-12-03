
import numpy as np

from sklearn.ensemble import RandomForestClassifier

from common.data import moons_main, load_train_test_split
from common.forest_pack import (
    forest_to_arrays,
    write_forest_pack,
    MAX_TREES,
    MAX_NODES,
)
from common.packs import read_pack


def main():
    X, y = moons_main()
    X_train, X_test, y_train, y_test = load_train_test_split(
        "moons",
        X,
        y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=1,
        criterion="gini",
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = np.mean(predictions == y_test)

    print("Random Forest")
    print("------------------------------")
    print("Trees:", len(model.estimators_))
    print("Features:", model.n_features_in_)
    print("Test accuracy:", accuracy)

    arrays, metadata = forest_to_arrays(model)

    print("\nPacked metadata:")
    print(metadata)

    # Validate dimensions.
    assert metadata["n_trees"] == 200
    assert arrays["feature"].shape == (MAX_TREES, MAX_NODES)
    assert arrays["class_distribution"].shape == (
        MAX_TREES,
        MAX_NODES,
        2
    )

    # Validate float32 representation.
    for name, array in arrays.items():
        assert array.dtype == np.float32, name

    # Save and reload.
    prefix = "out/packs/test_random_forest"

    write_forest_pack(model, prefix)

    loaded_arrays, loaded_meta = read_pack(prefix)

    assert loaded_meta["n_trees"] == 200

    for name in arrays:
        assert np.array_equal(arrays[name], loaded_arrays[name]), name

    print("\nAll forest pack tests passed!")


if __name__ == "__main__":
    main()
