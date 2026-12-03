import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from sklearn.ensemble import (
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.tree import DecisionTreeClassifier

from common.data import moons_main, load_train_test_split
from common.packs import read_pack
from common.boosting_pack import (
    write_gradient_boosting_pack,
    write_adaboost_pack,
)
from common.boosting_inference import BoostingEngine


SEED = 42


def check_probability_parity(reference, actual, name):
    max_error = np.max(np.abs(reference - actual))

    agreement = np.mean(
        np.argmax(reference, axis=1)
        == np.argmax(actual, axis=1)
    )

    print(f"{name} maximum probability error: {max_error:.8f}")
    print(f"{name} label agreement: {agreement * 100:.2f}%")

    assert max_error <= 1e-4, (
        f"{name} probability parity failed."
    )

    assert agreement >= 0.999, (
        f"{name} label parity failed."
    )


def run_gradient_boosting_test(engine, X_train, y_train, X_test):
    print("\nTesting Gradient Boosting inference...")

    model = GradientBoostingClassifier(
        n_estimators=10,
        learning_rate=0.3,
        max_depth=3,
        subsample=1.0,
        random_state=SEED,
    )

    model.fit(X_train, y_train)

    prefix = "out/packs/test_gradient_inference"

    write_gradient_boosting_pack(
        model,
        prefix,
    )

    arrays, metadata = read_pack(prefix)

    print("Pack rounds:", metadata["n_rounds"])

    actual = engine.gradient_predict_proba(
        X_test,
        prefix,
    )

    expected = model.predict_proba(X_test)

    check_probability_parity(
        expected,
        actual,
        "Gradient Boosting",
    )


    # Check partial-round inference against sklearn.
    staged_predictions = list(
        model.staged_predict_proba(X_test)
    )

    for rounds in [1, 3, 5]:
        actual_partial = engine.gradient_predict_proba(
            X_test,
            prefix,
            rounds=rounds,
        )

        # staged_predictions[0] = prediction after round 1
        # staged_predictions[2] = prediction after round 3
        # staged_predictions[4] = prediction after round 5
        expected_partial = staged_predictions[rounds - 1]

        check_probability_parity(
            expected_partial,
            actual_partial,
            f"Gradient Boosting ({rounds} rounds)",
        )


    print("Gradient Boosting inference: PASS")


def run_adaboost_test(engine, X_train, y_train, X_test):
    print("\nTesting AdaBoost inference...")

    model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(
            max_depth=1,
            random_state=SEED,
        ),
        n_estimators=10,
        learning_rate=1.0,
        random_state=SEED,
    )

    model.fit(X_train, y_train)

    # Placeholder history is sufficient for testing inference.
    # Actual round-by-round history will be generated during
    # final AdaBoost training.
    sample_weight_history = np.full(
        (len(model.estimators_) + 1, len(X_train)),
        1.0 / len(X_train),
        dtype=np.float32,
    )

    prefix = "out/packs/test_adaboost_inference"

    write_adaboost_pack(
        model,
        sample_weight_history,
        prefix,
    )

    arrays, metadata = read_pack(prefix)

    print("Pack rounds:", metadata["n_rounds"])

    actual = engine.adaboost_predict(
        X_test,
        prefix,
    )

    expected = model.predict(X_test)

    agreement = np.mean(actual == expected)

    print(
        "AdaBoost label agreement:",
        f"{agreement * 100:.2f}%",
    )

    assert agreement >= 0.999, (
        "AdaBoost label parity failed."
    )

    print("AdaBoost inference: PASS")


if __name__ == "__main__":
    X, y = moons_main()

    X_train, X_test, y_train, y_test = (
        load_train_test_split("moons_main", X, y)
    )

    engine = BoostingEngine()

    # Gradient Boosting
    run_gradient_boosting_test(
        engine,
        X_train,
        y_train,
        X_test,
    )

    # AdaBoost
    run_adaboost_test(
        engine,
        X_train,
        y_train,
        X_test,
    )

    print("\nALL BOOSTING INFERENCE TESTS PASSED!")
