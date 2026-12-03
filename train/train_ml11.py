
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import moons_main, load_train_test_split
from common.boosting_pack import write_gradient_boosting_pack
from common.boosting_inference import BoostingEngine
from common.manifest import add_entry
from common.parity import validate_model


SEED = 42
N_ESTIMATORS = 300
MAX_DEPTH = 3

PACK_DIR = ROOT / "out" / "packs"
METRICS_DIR = ROOT / "out" / "metrics"

CONFIGURATIONS = [
    (0.05, 1.0),
    (0.05, 0.5),
    (0.3, 1.0),
    (0.3, 0.5),
    (1.0, 1.0),
    (1.0, 0.5),
]


def save_metrics(name, settings, metrics):
    """Save metrics using the project's common JSON structure."""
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


def json_safe_curve(curve):
    """Convert non-finite validation losses to JSON null."""
    return [
        float(value) if np.isfinite(value) else None
        for value in curve
    ]


def train_configuration(
    engine,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    learning_rate,
    subsample,
):
    name = (
        f"ml11_gb_eta{str(learning_rate).replace('.', '')}"
        f"_sub{str(subsample).replace('.', '')}"
    )

    print("\n" + "=" * 65)
    print(f"Training: {name}")
    print("=" * 65)

    model = GradientBoostingClassifier(
        n_estimators=N_ESTIMATORS,
        learning_rate=learning_rate,
        max_depth=MAX_DEPTH,
        subsample=subsample,
        random_state=SEED,
    )

    model.fit(X_train, y_train)

    # Evaluate every boosting stage on validation data.
    validation_loss_curve = []

    for probabilities in model.staged_predict_proba(X_val):
        loss = log_loss(
            y_val,
            probabilities,
            labels=model.classes_,
        )
        validation_loss_curve.append(float(loss))

    validation_loss_curve = np.asarray(
        validation_loss_curve,
        dtype=np.float64,
    )

    # Select the minimum among finite validation losses.
    finite_rounds = np.flatnonzero(
        np.isfinite(validation_loss_curve)
    )

    if len(finite_rounds) == 0:
        raise RuntimeError(
            f"{name}: no finite validation losses were produced."
        )

    best_index = finite_rounds[
        np.argmin(validation_loss_curve[finite_rounds])
    ]

    early_stopping_round = int(best_index + 1)
    best_validation_loss = float(
        validation_loss_curve[best_index]
    )

    print("Total estimators trained:", N_ESTIMATORS)
    print("Trees selected for pack:", early_stopping_round)
    print("Best validation log-loss:", best_validation_loss)

    # Evaluate every stage on test data.
    staged_test_predictions = list(
        model.staged_predict_proba(X_test)
    )

    best_round_probabilities = staged_test_predictions[
        early_stopping_round - 1
    ]

    full_probabilities = staged_test_predictions[-1]

    best_round_accuracy = accuracy_score(
        y_test,
        model.classes_[
            np.argmax(best_round_probabilities, axis=1)
        ],
    )

    full_accuracy = accuracy_score(
        y_test,
        model.classes_[
            np.argmax(full_probabilities, axis=1)
        ],
    )

    best_round_test_loss = log_loss(
        y_test,
        best_round_probabilities,
        labels=model.classes_,
    )

    full_test_loss = log_loss(
        y_test,
        full_probabilities,
        labels=model.classes_,
    )

    print(
        f"Test accuracy at selected round: "
        f"{best_round_accuracy:.4f}"
    )
    print(
        f"Test accuracy at 300 rounds: "
        f"{full_accuracy:.4f}"
    )

    # Package only the trees through the selected early-stopping round.
    prefix = PACK_DIR / name

    safe_validation_curve = json_safe_curve(
        validation_loss_curve
    )

    extra_meta = {
        "validation_loss_curve": safe_validation_curve,
        "early_stopping_round": early_stopping_round,
        "best_validation_log_loss": best_validation_loss,
        "validation_samples": int(len(X_val)),
        "training_samples": int(len(X_train)),
        "max_depth": MAX_DEPTH,
        "n_estimators": N_ESTIMATORS,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "round_selection_metric": "validation_log_loss",
        "round_selection_method": "minimum_validation_loss",
    }

    arrays, pack_metadata = write_gradient_boosting_pack(
        model,
        str(prefix),
        max_nodes=15,
        extra_meta=extra_meta,
        n_rounds=early_stopping_round,
    )

    print(
        f"Pack saved: {prefix}.bin "
        f"({pack_metadata['n_rounds']} trees)"
    )

    # Compare the E2 pack against sklearn at the same selected round.
    def sklearn_selected_round(x):
        predictions = list(model.staged_predict_proba(x))
        return predictions[early_stopping_round - 1]

    pack_prefix = str(prefix)

    parity_result = validate_model(
        name,
        X_test,
        reference_fn=sklearn_selected_round,
        engine_fn=lambda x: engine.gradient_predict_proba(
            x,
            pack_prefix,
        ),
        classifier=False,
        tolerance=1e-4,
    )

    settings = {
        "algorithm": "GradientBoostingClassifier",
        "max_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "validation_fraction": 0.20,
        "max_nodes_per_tree": 15,
        "stored_estimators": early_stopping_round,
        "round_selection_metric": "validation_log_loss",
    }

    metrics = {
        "early_stopping_round": early_stopping_round,
        "validation_loss_curve": safe_validation_curve,
        "best_validation_log_loss": best_validation_loss,
        "test_accuracy_at_best_round": float(best_round_accuracy),
        "test_accuracy_at_300_rounds": float(full_accuracy),
        "test_log_loss_at_best_round": float(best_round_test_loss),
        "test_log_loss_at_300_rounds": float(full_test_loss),
        "parity": parity_result,
    }

    save_metrics(name, settings, metrics)

    # Register the binary pack in manifest_a.json.
    add_entry(
        file_path=str(prefix.with_suffix(".bin")),
        artifact_type="pack",
        inputs=["x"],
        outputs=["probabilities"],
        labels=[int(c) for c in model.classes_],
        preprocessing="None",
        engine="E2",
    )

    print(f"Manifest entry registered: {name}")

    return {
        "name": name,
        "early_stopping_round": early_stopping_round,
        "best_validation_loss": best_validation_loss,
        "test_accuracy": float(best_round_accuracy),
        "full_test_accuracy": float(full_accuracy),
        "parity_passed": parity_result["passed"],
    }


def main():
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading moons_main dataset...")

    X, y = moons_main()

    X_train_full, X_test, y_train_full, y_test = (
        load_train_test_split("moons_main", X, y)
    )

    # Keep the original test split untouched.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        stratify=y_train_full,
        random_state=SEED,
    )

    print("Dataset shape:", X.shape)
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Test samples:", len(X_test))

    engine = BoostingEngine()

    results = []

    for learning_rate, subsample in CONFIGURATIONS:
        result = train_configuration(
            engine=engine,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            learning_rate=learning_rate,
            subsample=subsample,
        )

        results.append(result)

    print("\n" + "=" * 65)
    print("GRADIENT BOOSTING TRAINING SUMMARY")
    print("=" * 65)

    for result in results:
        print(
            f"{result['name']}: "
            f"best round={result['early_stopping_round']}, "
            f"test accuracy={result['test_accuracy']:.4f}, "
            f"full accuracy={result['full_test_accuracy']:.4f}, "
            f"parity={result['parity_passed']}"
        )

    print("\nAll six Gradient Boosting configurations completed.")


if __name__ == "__main__":
    main()
