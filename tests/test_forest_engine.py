
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from common.data import moons_main, load_train_test_split
from common.forest_pack import write_forest_pack
from common.packs import read_pack
from common.forest_inference import ForestEngine


def main():
    # Dataset
    X, y = moons_main()

    X_train, X_test, y_train, y_test = load_train_test_split(
        "moons",
        X,
        y
    )

    # Train Random Forest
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

    print("Sklearn Random Forest")
    print("------------------------------")
    print("Trees:", len(model.estimators_))
    print("Test accuracy:", model.score(X_test, y_test))

    # Save and reload forest pack
    prefix = "out/packs/test_random_forest"

    write_forest_pack(model, prefix)

    arrays, metadata = read_pack(prefix)

    # Load E2 engine
    engine = ForestEngine(
        "out/models/engine_tree_b2500.tflite"
    )

    # Run inference
    probabilities = engine.predict_proba(
        X_test,
        arrays,
        metadata
    )

    predictions = engine.predict(
        X_test,
        arrays,
        metadata
    )

    # Compare with sklearn
    sklearn_probabilities = model.predict_proba(X_test)
    sklearn_predictions = model.predict(X_test)

    print("\nForest engine validation")
    print("------------------------------")

    print("Engine probability shape:", probabilities.shape)

    max_probability_error = np.max(
        np.abs(probabilities - sklearn_probabilities)
    )

    agreement = np.mean(
        predictions == sklearn_predictions
    ) * 100

    accuracy = np.mean(
        predictions == y_test
    )

    print("Maximum probability error:", max_probability_error)
    print("Prediction agreement:", agreement, "%")
    print("Engine test accuracy:", accuracy)

    print(
        "Probability parity:",
        "PASS" if np.allclose(
            probabilities,
            sklearn_probabilities,
            atol=1e-4,
            rtol=1e-4
        ) else "FAIL"
    )

    print(
        "Label parity:",
        "PASS" if agreement >= 99.9 else "FAIL"
    )

    if agreement < 99.9:
        mismatches = np.where(
            predictions != sklearn_predictions
        )[0]

        print("\nMismatch indices:", mismatches[:20])

    assert np.allclose(
        probabilities,
        sklearn_probabilities,
        atol=1e-4,
        rtol=1e-4
    ), "Probability parity failed."

    assert agreement >= 99.9, "Label parity failed."

    print("\nALL FOREST ENGINE TESTS PASSED!")


if __name__ == "__main__":
    main()
