
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import moons_main, load_train_test_split
from common.boosting_pack import write_adaboost_pack
from common.boosting_inference import BoostingEngine
from common.manifest import add_entry
from common.parity import validate_model


SEED = 42
N_ESTIMATORS = 100
LEARNING_RATE = 1.0

PACK_DIR = ROOT / "out" / "packs"
METRICS_DIR = ROOT / "out" / "metrics"


class TrackingDecisionTreeClassifier(DecisionTreeClassifier):
    """Decision stump that records the weights used during fitting."""

    weight_history = []

    def fit(
        self,
        X,
        y,
        sample_weight=None,
        check_input=True,
    ):
        if sample_weight is None:
            raise ValueError(
                "AdaBoost must provide sample weights to each stump."
            )

        type(self).weight_history.append(
            np.asarray(sample_weight, dtype=np.float64).copy()
        )

        return super().fit(
            X,
            y,
            sample_weight=sample_weight,
            check_input=check_input,
        )


def build_sample_weight_history(model, captured_history, X_train, y_train):
    """
    Construct the actual sample-weight history.

    Rows 0 through n_rounds-1 are the weights supplied to each
    fitted stump by sklearn.

    The final row is the normalized hypothetical update after
    the final stump, included for the 100-round weight visualization.
    """
    n_rounds = len(model.estimators_)

    if len(captured_history) < n_rounds:
        raise RuntimeError(
            "Captured fewer weight rows than fitted estimators: "
            f"{len(captured_history)} vs {n_rounds}"
        )

    history = [
        np.asarray(captured_history[i], dtype=np.float64).copy()
        for i in range(n_rounds)
    ]

    # Calculate the post-final-round update.
    last_estimator = model.estimators_[-1]
    last_weights = history[-1].copy()

    last_predictions = last_estimator.predict(X_train)
    incorrect = last_predictions != y_train

    last_error = float(model.estimator_errors_[n_rounds - 1])
    last_alpha = float(model.estimator_weights_[n_rounds - 1])

    if 0.0 < last_error < 0.5:
        updated_weights = last_weights * np.exp(
            last_alpha * incorrect * (last_weights > 0)
        )

        weight_sum = updated_weights.sum()

        if not np.isfinite(weight_sum) or weight_sum <= 0:
            raise RuntimeError(
                "Invalid sample-weight sum after final AdaBoost round."
            )

        updated_weights /= weight_sum
    else:
        # A perfect classifier requires no further reweighting.
        updated_weights = last_weights.copy()

    history.append(updated_weights)

    history = np.asarray(history, dtype=np.float64)

    if history.shape != (
        n_rounds + 1,
        len(X_train),
    ):
        raise RuntimeError(
            f"Unexpected weight history shape: {history.shape}"
        )

    if not np.all(np.isfinite(history)):
        raise RuntimeError("Weight history contains non-finite values.")

    if np.any(history < 0):
        raise RuntimeError("Weight history contains negative values.")

    row_sums = history.sum(axis=1)

    if not np.allclose(row_sums, 1.0, atol=1e-8):
        raise RuntimeError(
            "Sample weights are not normalized across all rounds."
        )

    return history.astype(np.float32)


def save_metrics(name, settings, metrics):
    output = {
        "name": name,
        "date": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "dataset": "moons_main",
        "settings": settings,
        "metrics": metrics,
    }

    path = METRICS_DIR / f"{name}_metrics.json"

    with open(path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, allow_nan=False)

    print(f"Metrics saved: {path}")


def main():
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    name = "ml11_adaboost_moons"

    print("Loading moons_main dataset...")

    X, y = moons_main()

    X_train, X_test, y_train, y_test = (
        load_train_test_split("moons_main", X, y)
    )

    print("Dataset shape:", X.shape)
    print("Training samples:", len(X_train))
    print("Test samples:", len(X_test))

    # Reset the tracker before training.
    TrackingDecisionTreeClassifier.weight_history = []

    model = AdaBoostClassifier(
        estimator=TrackingDecisionTreeClassifier(
            max_depth=1,
            random_state=SEED,
        ),
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        random_state=SEED,
    )

    print("\nTraining AdaBoost...")
    model.fit(X_train, y_train)

    actual_rounds = len(model.estimators_)

    print("Requested estimators:", N_ESTIMATORS)
    print("Actual estimators:", actual_rounds)

    if actual_rounds == 0:
        raise RuntimeError("AdaBoost did not fit any estimators.")

    # Verify every fitted estimator is a decision stump.
    for i, estimator in enumerate(model.estimators_):
        if estimator.tree_.max_depth > 1:
            raise RuntimeError(
                f"Estimator {i} exceeds the depth-1 limit."
            )

    # Capture and validate the real sample-weight history.
    history = build_sample_weight_history(
        model,
        TrackingDecisionTreeClassifier.weight_history,
        X_train,
        y_train,
    )

    print("Sample-weight history shape:", history.shape)

    # Check sklearn predictions.
    predictions = model.predict(X_test)

    test_accuracy = float(
        np.mean(predictions == y_test)
    )

    print(f"Test accuracy: {test_accuracy:.4f}")

    # Calculate per-round weight concentration.
    effective_sample_sizes = (
        1.0 / np.sum(history.astype(np.float64) ** 2, axis=1)
    )

    maximum_weights = np.max(history, axis=1)

    # Package the ensemble.
    prefix = PACK_DIR / name

    extra_meta = {
        "n_estimators_requested": N_ESTIMATORS,
        "learning_rate": LEARNING_RATE,
        "max_depth": 1,
        "sample_weight_history_includes_final_update": True,
        "sample_weight_history_description": (
            "Initial uniform weights, weights used before each "
            "fitted estimator, and the normalized update after "
            "the final estimator."
        ),
    }

    arrays, metadata = write_adaboost_pack(
        model,
        history,
        str(prefix),
        max_nodes=15,
        extra_meta=extra_meta,
    )

    print(f"Pack saved: {prefix}.bin")
    print("Stored rounds:", metadata["n_rounds"])

    # Validate E2 against sklearn.
    engine = BoostingEngine()

    parity_result = validate_model(
        name,
        X_test,
        reference_fn=lambda x: model.predict(x),
        engine_fn=lambda x: engine.adaboost_predict(
            x,
            str(prefix),
        ),
        classifier=True,
        tolerance=1e-4,
    )

    if not parity_result["passed"]:
        raise RuntimeError("AdaBoost E2 parity validation failed.")

    settings = {
        "algorithm": "AdaBoostClassifier",
        "n_estimators": N_ESTIMATORS,
        "actual_estimators": actual_rounds,
        "learning_rate": LEARNING_RATE,
        "base_estimator": "DecisionTreeClassifier",
        "max_depth": 1,
        "sample_weight_tracking": True,
    }

    metrics = {
        "test_accuracy": test_accuracy,
        "estimator_weights": (
            model.estimator_weights_[:actual_rounds].tolist()
        ),
        "estimator_errors": (
            model.estimator_errors_[:actual_rounds].tolist()
        ),
        "sample_weight_history_shape": list(history.shape),
        "sample_weight_history": history.tolist(),
        "maximum_sample_weight_per_round": (
            maximum_weights.tolist()
        ),
        "effective_sample_size_per_round": (
            effective_sample_sizes.tolist()
        ),
        "parity": parity_result,
    }

    save_metrics(name, settings, metrics)

    # Register the binary pack.
    add_entry(
        file_path=str(prefix.with_suffix(".bin")),
        artifact_type="pack",
        inputs=["x"],
        outputs=["predicted_class"],
        labels=[int(c) for c in model.classes_],
        preprocessing="None",
        engine="E2",
    )

    print("Manifest entry registered:", name)

    print("\n" + "=" * 60)
    print("ADABOOST TRAINING SUMMARY")
    print("=" * 60)
    print("Estimators:", actual_rounds)
    print("Test accuracy:", f"{test_accuracy:.4f}")
    print("Weight history:", history.shape)
    print("Parity:", "PASS")
    print("\nAdaBoost training completed successfully.")


if __name__ == "__main__":
    main()
