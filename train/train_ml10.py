
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import (
    SEED,
    breast_cancer,
    moons_main,
    load_train_test_split,
)
from common.forest_pack import write_forest_pack
from common.forest_inference import ForestEngine
from common.manifest import add_entry


ENGINE_PATH = ROOT / "out/models/engine_tree_b2500.tflite"
PACK_DIR = ROOT / "out/packs"
METRICS_DIR = ROOT / "out/metrics"
GOLDEN_DIR = ROOT / "out/golden"

TREE_COUNTS = [1, 5, 10, 20, 50, 100, 150, 200]
N_TREES = 200
MAX_DEPTH = 12
GOLDEN_COUNT = 20


CONFIGURATIONS = [
    ("ml10_bc_m1", "breast_cancer", 1),
    ("ml10_bc_m5", "breast_cancer", 5),
    ("ml10_bc_m30", "breast_cancer", 30),
    ("ml10_moons_m1", "moons", 1),
    ("ml10_moons_m2", "moons", 2),
]


def load_dataset(dataset_name):
    if dataset_name == "breast_cancer":
        X, y = breast_cancer()
    elif dataset_name == "moons":
        X, y = moons_main()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return load_train_test_split(
        dataset_name,
        X,
        y
    )


def calculate_oob_curve(model, X_train, y_train):
    """
    Calculate cumulative OOB error as trees are added.

    Each tree contributes predictions only for samples that
    were excluded from that tree's bootstrap sample.
    """

    classes = np.asarray(model.classes_)
    n_samples = len(X_train)

    probability_sum = np.zeros(
        (n_samples, len(classes)),
        dtype=np.float64
    )
    vote_count = np.zeros(n_samples, dtype=np.int32)

    curve = []
    checkpoints = set(TREE_COUNTS)

    bootstrap_samples = model.estimators_samples_

    for tree_index, (tree, sampled_indices) in enumerate(
        zip(model.estimators_, bootstrap_samples),
        start=1
    ):
        in_bag = np.zeros(n_samples, dtype=bool)
        in_bag[np.asarray(sampled_indices, dtype=np.int64)] = True

        oob_indices = np.flatnonzero(~in_bag)

        if len(oob_indices):
            probabilities = tree.predict_proba(
                X_train[oob_indices]
            )

            # Align the tree's class columns with forest.classes_.
            for column, class_label in enumerate(tree.classes_):
                forest_column = np.where(classes == class_label)[0][0]
                probability_sum[oob_indices, forest_column] += (
                    probabilities[:, column]
                )

            vote_count[oob_indices] += 1

        if tree_index in checkpoints:
            covered = vote_count > 0

            if np.any(covered):
                averaged = (
                    probability_sum[covered]
                    / vote_count[covered, None]
                )

                predictions = classes[np.argmax(averaged, axis=1)]

                error = float(
                    np.mean(predictions != y_train[covered])
                )
            else:
                error = None

            curve.append({
                "n_trees": tree_index,
                "oob_error": error,
                "oob_accuracy": (
                    1.0 - error if error is not None else None
                ),
                "coverage": float(np.mean(covered)),
                "covered_samples": int(np.sum(covered)),
            })

    return curve


def calculate_test_curve(model, X_test, y_test):
    """
    Calculate test error using the first B trees of the forest.
    """

    classes = np.asarray(model.classes_)

    probability_sum = np.zeros(
        (len(X_test), len(classes)),
        dtype=np.float64
    )

    curve = []
    checkpoints = set(TREE_COUNTS)

    for tree_index, tree in enumerate(
        model.estimators_,
        start=1
    ):
        probabilities = tree.predict_proba(X_test)

        for column, class_label in enumerate(tree.classes_):
            forest_column = np.where(classes == class_label)[0][0]
            probability_sum[:, forest_column] += probabilities[:, column]

        if tree_index in checkpoints:
            averaged = probability_sum / tree_index
            predictions = classes[np.argmax(averaged, axis=1)]

            error = float(np.mean(predictions != y_test))

            curve.append({
                "n_trees": tree_index,
                "test_error": error,
                "test_accuracy": 1.0 - error,
            })

    return curve


def save_golden(name, X_test, probabilities):
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    count = min(GOLDEN_COUNT, len(X_test))

    indices = rng.choice(
        len(X_test),
        size=count,
        replace=False
    )

    golden_input = np.asarray(
        X_test[indices],
        dtype=np.float32
    )

    golden_output = np.asarray(
        probabilities[indices],
        dtype=np.float32
    )

    np.save(
        GOLDEN_DIR / f"{name}_golden_in.npy",
        golden_input
    )

    np.save(
        GOLDEN_DIR / f"{name}_golden_out.npy",
        golden_output
    )


def train_configuration(name, dataset_name, min_samples_leaf):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    X_train, X_test, y_train, y_test = load_dataset(dataset_name)

    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    print("Dataset:", dataset_name)
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
    print("Minimum samples per leaf:", min_samples_leaf)

    model = RandomForestClassifier(
        n_estimators=N_TREES,
        max_depth=MAX_DEPTH,
        min_samples_leaf=min_samples_leaf,
        criterion="gini",
        bootstrap=True,
        oob_score=True,
        random_state=SEED,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    sklearn_predictions = model.predict(X_test)
    sklearn_probabilities = model.predict_proba(X_test)

    train_accuracy = float(model.score(X_train, y_train))
    test_accuracy = float(model.score(X_test, y_test))

    print("\nSklearn results")
    print("Train accuracy:", train_accuracy)
    print("Test accuracy:", test_accuracy)
    print("Sklearn OOB score:", float(model.oob_score_))

    # Calculate OOB and truncated-forest curves.
    print("\nCalculating OOB error curve...")
    oob_curve = calculate_oob_curve(
        model,
        X_train,
        y_train
    )

    print("Calculating test error curve...")
    test_curve = calculate_test_curve(
        model,
        X_test,
        y_test
    )

    # Generate fixed-size forest pack.
    prefix = PACK_DIR / name

    arrays, metadata = write_forest_pack(
        model,
        prefix,
        extra_meta={
            "dataset": dataset_name,
            "seed": SEED,
            "max_depth": MAX_DEPTH,
        }
    )

    # Run E2 engine parity on deterministic test samples.
    rng = np.random.default_rng(SEED)
    count = min(GOLDEN_COUNT, len(X_test))

    indices = rng.choice(
        len(X_test),
        size=count,
        replace=False
    )

    X_golden = X_test[indices]
    expected_probabilities = model.predict_proba(X_golden)

    engine = ForestEngine(ENGINE_PATH)

    actual_probabilities = engine.predict_proba(
        X_golden,
        arrays,
        metadata
    )

    actual_predictions = np.asarray(metadata["classes"])[
        np.argmax(actual_probabilities, axis=1)
    ]

    expected_predictions = model.predict(X_golden)

    max_probability_error = float(
        np.max(
            np.abs(
                expected_probabilities - actual_probabilities
            )
        )
    )

    label_agreement = float(
        np.mean(actual_predictions == expected_predictions)
    )

    probability_parity = bool(
        np.allclose(
            actual_probabilities,
            expected_probabilities,
            atol=1e-4,
            rtol=1e-4
        )
    )

    label_parity = label_agreement >= 0.999

    engine_parity = probability_parity and label_parity

    print("\nEngine parity")
    print("Maximum probability error:", max_probability_error)
    print("Label agreement:", label_agreement * 100, "%")
    print("Probability parity:", probability_parity)
    print("Label parity:", label_parity)
    print("Overall parity:", "PASS" if engine_parity else "FAIL")

    # Save golden files using the engine's output.
    save_golden(
        name,
        X_golden,
        actual_probabilities
    )

    # Metrics.
    metrics = {
        "name": name,
        "date": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "dataset": dataset_name,
        "settings": {
            "n_estimators": N_TREES,
            "max_depth": MAX_DEPTH,
            "min_samples_leaf": min_samples_leaf,
            "criterion": "gini",
            "bootstrap": True,
            "oob_score": True,
        },
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "sklearn_oob_score": float(model.oob_score_),
        "oob_error_vs_trees": oob_curve,
        "test_error_vs_trees": test_curve,
        "engine_max_probability_error": max_probability_error,
        "engine_label_agreement": label_agreement,
        "engine_probability_parity": probability_parity,
        "engine_label_parity": label_parity,
        "engine_parity_pass": engine_parity,
        "golden_samples": count,
        "n_features": int(model.n_features_in_),
        "classes": model.classes_.tolist(),
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = METRICS_DIR / f"{name}_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Register pack only after successful parity.
    if engine_parity:
        add_entry(
            file_path=prefix.with_suffix(".bin"),
            artifact_type="pack",
            inputs=["x"],
            outputs=["probabilities"],
            labels=model.classes_.tolist(),
            preprocessing="None",
            engine="engine_tree_b2500.tflite",
        )
    else:
        raise RuntimeError(
            f"{name}: E2 engine parity failed. "
            "Pack was not registered."
        )

    print("\nSaved metrics:", metrics_path)
    print("Configuration completed:", name)

    return metrics


def main():
    if not ENGINE_PATH.exists():
        raise FileNotFoundError(
            f"Missing E2 engine: {ENGINE_PATH}"
        )

    results = []

    for name, dataset_name, min_samples_leaf in CONFIGURATIONS:
        metrics = train_configuration(
            name,
            dataset_name,
            min_samples_leaf
        )
        results.append(metrics)

    print("\n" + "=" * 65)
    print("ML-10 RANDOM FOREST SUMMARY")
    print("=" * 65)

    for result in results:
        print(
            f"{result['name']:20s} "
            f"Test accuracy: {result['test_accuracy']:.4f} "
            f"Parity: {result['engine_parity_pass']}"
        )

    print("\nAll five ML-10 configurations completed successfully.")


if __name__ == "__main__":
    main()
