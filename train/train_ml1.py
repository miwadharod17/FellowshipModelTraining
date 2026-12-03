import sys
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.custom_tree import CustomDecisionTree
from common.custom_tree_pack import (
    custom_tree_to_arrays,
    write_custom_tree_pack,
)
from common.data import (
    SEED,
    load_train_test_split,
    moons_main,
)
from common.manifest import add_entry
from common.parity import validate_model

PACK_DIR = PROJECT_ROOT / "out" / "packs"
METRICS_DIR = PROJECT_ROOT / "out" / "metrics"
MODEL_DIR = PROJECT_ROOT / "out" / "models"

ENGINE_PATH = MODEL_DIR / "engine_tree_b2500.tflite"
ENGINE_NAME = ENGINE_PATH.name

MAX_FEATURES = 10
BATCH_SIZE = 2500
MAX_DEPTH = 12

CRITERIA = ["gini", "entropy", "gain_ratio"]
LEAF_SIZES = [1, 5, 20]
DEPTH_LIMITS = [1, 2, 3, 5, 8, 12]


def reference_predict(model, X, depth_limit=12, alpha_limit=-1):
    """Predict using a custom tree with optional depth and alpha limits."""
    predictions = []

    arrays, _ = custom_tree_to_arrays(model)

    for sample in X:
        node_id = 0

        while True:
            node = model.nodes[node_id]

            if node["feature"] == -1:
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


def create_engine_runner(arrays, meta):
    """Create a callable that invokes the existing TFLite tree engine."""

    interpreter = tf.lite.Interpreter(
        model_path=str(ENGINE_PATH)
    )
    interpreter.allocate_tensors()

    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()

    input_map = {
        item["name"].split(":")[0].split("/")[-1]: item
        for item in inputs
    }

    static_values = {
        **arrays,
        "node_count": np.array(
            meta["node_count"], dtype=np.float32
        ),
        "depth_limit": np.array(
            MAX_DEPTH, dtype=np.float32
        ),
        "alpha_limit": np.array(
            -1, dtype=np.float32
        ),
    }

    def run(X):
        X = np.asarray(X, dtype=np.float32)

        if X.shape[1] > MAX_FEATURES:
            raise ValueError("Too many input features.")

        padded = np.zeros(
            (BATCH_SIZE, MAX_FEATURES),
            dtype=np.float32,
        )
        padded[:len(X), :X.shape[1]] = X

        values = {
            **static_values,
            "x": padded,
        }

        for name, tensor in input_map.items():
            if name not in values:
                raise KeyError(f"Missing engine input: {name}")

            interpreter.set_tensor(
                tensor["index"],
                np.asarray(
                    values[name],
                    dtype=tensor["dtype"],
                ),
            )

        interpreter.invoke()

        probability_output = next(
            item for item in outputs
            if len(item["shape"]) == 2
        )

        probabilities = interpreter.get_tensor(
            probability_output["index"]
        )

        return np.argmax(
            probabilities[:len(X)],
            axis=1,
        )

    return run


def calculate_depth_metrics(model, X_train, y_train, X_test, y_test):
    results = {}

    for limit in DEPTH_LIMITS:
        train_predictions = reference_predict(
            model, X_train, depth_limit=limit
        )
        test_predictions = reference_predict(
            model, X_test, depth_limit=limit
        )

        results[str(limit)] = {
            "train_accuracy": float(
                np.mean(train_predictions == y_train)
            ),
            "test_accuracy": float(
                np.mean(test_predictions == y_test)
            ),
        }

    return results


def calculate_alpha_metrics(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
):
    arrays, _ = custom_tree_to_arrays(model)

    alphas = np.unique(
        arrays["effective_alpha"][
            arrays["effective_alpha"] >= 0
        ]
    )

    thresholds = np.concatenate((
        np.array([-1.0], dtype=np.float32),
        alphas,
    ))

    results = []

    for threshold in thresholds:
        train_predictions = reference_predict(
            model,
            X_train,
            alpha_limit=float(threshold),
        )

        test_predictions = reference_predict(
            model,
            X_test,
            alpha_limit=float(threshold),
        )

        results.append({
            "alpha": float(threshold),
            "train_accuracy": float(
                np.mean(train_predictions == y_train)
            ),
            "test_accuracy": float(
                np.mean(test_predictions == y_test)
            ),
        })

    return results


def cross_validate_alpha(
    X,
    y,
    criterion,
    min_samples_leaf,
    alpha_grid,
):
    """
    Evaluate the same alpha thresholds across stratified folds.
    Each fold fits its own independent decision tree.
    """

    splitter = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=SEED,
    )

    fold_scores = {
        float(alpha): []
        for alpha in alpha_grid
    }

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(X, y),
        start=1,
    ):
        X_fold_train = X[train_idx]
        y_fold_train = y[train_idx]

        X_fold_val = X[val_idx]
        y_fold_val = y[val_idx]

        model = CustomDecisionTree(
            criterion=criterion,
            max_depth=MAX_DEPTH,
            min_samples_leaf=min_samples_leaf,
        ).fit(X_fold_train, y_fold_train)

        for alpha in alpha_grid:
            predictions = reference_predict(
                model,
                X_fold_val,
                alpha_limit=float(alpha),
            )

            accuracy = float(
                np.mean(predictions == y_fold_val)
            )

            fold_scores[float(alpha)].append(accuracy)

        print(f"  CV fold {fold}/10 complete")

    results = []

    for alpha, scores in fold_scores.items():
        results.append({
            "alpha": alpha,
            "mean_accuracy": float(np.mean(scores)),
            "std_accuracy": float(np.std(scores, ddof=1)),
            "fold_scores": scores,
        })

    return results


def save_metrics(name, settings, metrics):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "name": name,
        "date": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "dataset": {
            "name": "moons",
            "samples": 300,
            "features": 2,
            "noise": 0.25,
            "split": "stratified 70/30",
        },
        "settings": settings,
        **metrics,
    }

    path = METRICS_DIR / f"{name}_metrics.json"

    with path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return path


def main():
    if not ENGINE_PATH.is_file():
        raise FileNotFoundError(
            f"Missing TFLite engine: {ENGINE_PATH}"
        )

    PACK_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = moons_main()

    X_train, X_test, y_train, y_test = (
        load_train_test_split("moons", X, y)
    )

    print("Dataset:", X.shape)
    print("Training samples:", len(X_train))
    print("Test samples:", len(X_test))

    # Register the shared engine. Existing manifest entries
    # with this ID are replaced rather than duplicated.
    add_entry(
        ENGINE_PATH,
        artifact_type="engine",
        inputs=["x", "feature", "threshold", "left", "right",
                "depth", "effective_alpha", "class_distribution",
                "node_count", "depth_limit", "alpha_limit"],
        outputs=["class_probabilities"],
        labels=["0", "1"],
        preprocessing="Two input features padded to 10 float32 features",
    )

    summary = []

    for criterion in CRITERIA:
        for leaf_size in LEAF_SIZES:

            name = (
                f"ml1_moons_{criterion}_leaf{leaf_size}"
            )

            print("\n" + "=" * 65)
            print("Training:", name)
            print("=" * 65)

            settings = {
                "criterion": criterion,
                "max_depth": MAX_DEPTH,
                "min_samples_leaf": leaf_size,
            }

            # 1. Train final model.
            model = CustomDecisionTree(
                criterion=criterion,
                max_depth=MAX_DEPTH,
                min_samples_leaf=leaf_size,
            ).fit(X_train, y_train)

            # 2. Generate pack.
            pack_prefix = PACK_DIR / name

            arrays, meta = write_custom_tree_pack(
                model,
                pack_prefix,
                extra_meta={
                    "dataset": "moons",
                    "seed": SEED,
                    "min_samples_leaf": leaf_size,
                },
            )

            # 3. Evaluate final model.
            train_predictions = model.predict(X_train)
            test_predictions = model.predict(X_test)

            train_accuracy = float(
                np.mean(train_predictions == y_train)
            )
            test_accuracy = float(
                np.mean(test_predictions == y_test)
            )

            print("Nodes:", meta["node_count"])
            print("Depth:", meta["max_depth"])
            print("Train accuracy:", train_accuracy)
            print("Test accuracy:", test_accuracy)

            # 4. Validate through TFLite.
            engine_fn = create_engine_runner(arrays, meta)

            parity = validate_model(
                name=name,
                X_test=X_test,
                reference_fn=model.predict,
                engine_fn=engine_fn,
                classifier=True,
            )

            if not parity["passed"]:
                raise RuntimeError(
                    f"TFLite parity failed for {name}"
                )

            # 5. Depth-limit metrics.
            depth_metrics = calculate_depth_metrics(
                model,
                X_train,
                y_train,
                X_test,
                y_test,
            )

            # 6. Alpha pruning metrics.
            alpha_metrics = calculate_alpha_metrics(
                model,
                X_train,
                y_train,
                X_test,
                y_test,
            )

            # 7. Stratified 10-fold CV.
            alpha_grid = [
                item["alpha"]
                for item in alpha_metrics
            ]

            cv_metrics = cross_validate_alpha(
                X_train,
                y_train,
                criterion,
                leaf_size,
                alpha_grid,
            )

            # 8. Save metrics.
            metrics_path = save_metrics(
                name,
                settings,
                {
                    "node_count": meta["node_count"],
                    "actual_max_depth": meta["max_depth"],
                    "train_accuracy": train_accuracy,
                    "test_accuracy": test_accuracy,
                    "depth_metrics": depth_metrics,
                    "alpha_metrics": alpha_metrics,
                    "cross_validation": {
                        "folds": 10,
                        "stratified": True,
                        "alpha_curve": cv_metrics,
                    },
                    "tflite_parity": parity,
                },
            )

            # 9. Register the binary pack.
            add_entry(
                pack_prefix.with_suffix(".bin"),
                artifact_type="pack",
                inputs=["x"],
                outputs=["class_probabilities"],
                labels=[str(c) for c in model.classes_],
                preprocessing=(
                    "Two moons features; float32; "
                    "padded to 10 engine features"
                ),
                engine=ENGINE_NAME,
            )

            summary.append({
                "name": name,
                "nodes": meta["node_count"],
                "depth": meta["max_depth"],
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "parity": parity["label_agreement"],
                "metrics_file": metrics_path.name,
            })

            print("Metrics saved:", metrics_path)

    print("\n" + "=" * 65)
    print("ML-1 TRAINING SUMMARY")
    print("=" * 65)

    for result in summary:
        print(
            f"{result['name']}: "
            f"nodes={result['nodes']}, "
            f"test_acc={result['test_accuracy']:.4f}, "
            f"parity={result['parity']:.4f}"
        )

    print("\nAll nine ML-1 models completed successfully.")


if __name__ == "__main__":
    main()
