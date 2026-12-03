
import sys
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import (
    wine,
    digits8,
    mnist_standard_split,
    load_train_test_split,
)
from common.packs import read_pack
from common.manifest import add_entry


PACK_DIR = ROOT / "out" / "packs"
MODEL_DIR = ROOT / "out" / "pca_models"
ENGINE_PATH = ROOT / "out" / "models" / "engine_projection_b2500.tflite"
GOLDEN_DIR = ROOT / "out" / "golden"
METRICS_DIR = ROOT / "out" / "metrics"
MANIFEST_PATH = ROOT / "out" / "manifest_a.json"

BATCH_SIZE = 2500
MAX_FEATURES = 784
TOLERANCE_ATOL = 1e-4
TOLERANCE_RTOL = 1e-4

PACK_NAMES = [
    "ml5_wine_scaled",
    "ml5_wine_unscaled",
    "ml5_digits8_centered",
    "ml5_mnist_pca32",
]


def load_test_data(name):
    if name in ("ml5_wine_scaled", "ml5_wine_unscaled"):
        X, y = wine()
        _, X_test, _, _ = load_train_test_split("wine", X, y)

    elif name == "ml5_digits8_centered":
        X, y = digits8()
        _, X_test, _, _ = load_train_test_split("digits8", X, y)

    elif name == "ml5_mnist_pca32":
        _, _, _, _, X_test, _ = mnist_standard_split()
        X_test = X_test.reshape(len(X_test), -1)
        X_test = X_test.astype(np.float32) / 255.0

    else:
        raise ValueError(f"Unknown dataset: {name}")

    return np.asarray(X_test, dtype=np.float32)


def load_pack(name):
    result = read_pack(PACK_DIR / name)

    if isinstance(result, tuple):
        arrays = result[0]
    else:
        arrays = result

    required = {
        "mean",
        "scale",
        "components",
        "component_mask",
        "explained_variance",
        "explained_variance_ratio",
    }

    missing = required - set(arrays.keys())
    if missing:
        raise ValueError(f"{name}: missing arrays: {missing}")

    return arrays


def run_engine(interpreter, x, mean, scale, components, mask):
    x_batch = np.zeros(
        (BATCH_SIZE, MAX_FEATURES),
        dtype=np.float32,
    )
    x_batch[:len(x)] = x

    inputs = {
        0: x_batch,
        1: mean,
        2: scale,
        3: components,
        4: mask,
    }

    for index, value in inputs.items():
        interpreter.set_tensor(index, value)

    interpreter.invoke()

    projection = interpreter.get_tensor(12)[:len(x)]
    reconstruction = interpreter.get_tensor(16)[:len(x)]

    return projection, reconstruction


def calculate_metrics(name, interpreter):
    arrays = load_pack(name)
    X_test_original = load_test_data(name)

    if X_test_original.shape[1] > MAX_FEATURES:
        raise ValueError(f"{name}: more than 784 input features.")

    n_features = X_test_original.shape[1]

    X_test = np.zeros(
        (len(X_test_original), MAX_FEATURES),
        dtype=np.float32,
    )
    X_test[:, :n_features] = X_test_original

    mean = arrays["mean"]
    scale = arrays["scale"]
    components = arrays["components"]
    mask = arrays["component_mask"]

    safe_scale = np.where(
        np.abs(scale) < 1e-12,
        1.0,
        scale,
    ).astype(np.float32)

    # High-precision reference calculation.
    X_scaled_64 = (
        X_test.astype(np.float64) - mean.astype(np.float64)
    ) / safe_scale.astype(np.float64)

    components_64 = components.astype(np.float64)
    mask_64 = mask.astype(np.float64)

    expected_projection_64 = X_scaled_64 @ components_64.T

    expected_reconstruction_scaled_64 = (
        expected_projection_64 * mask_64
    ) @ components_64

    expected_reconstruction_64 = (
        expected_reconstruction_scaled_64
        * safe_scale.astype(np.float64)
        + mean.astype(np.float64)
    )

    # Keep float64 references for validation.
    expected_projection = expected_projection_64
    expected_reconstruction = expected_reconstruction_64

    # Test the engine on the complete test set in chunks.
    max_projection_error = 0.0
    max_reconstruction_error = 0.0
    parity_pass = True

    max_projection_ratio = 0.0
    max_reconstruction_ratio = 0.0
    projection_failures = 0
    reconstruction_failures = 0

    for start in range(0, len(X_test), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X_test))
        x_chunk = X_test[start:end]

        actual_projection, actual_reconstruction = run_engine(
            interpreter,
            x_chunk,
            mean,
            safe_scale,
            components,
            mask,
        )

        reference_projection = expected_projection[start:end]
        reference_reconstruction = expected_reconstruction[start:end]

        projection_error = float(
            np.max(np.abs(actual_projection - reference_projection))
        )
        reconstruction_error = float(
            np.max(np.abs(actual_reconstruction - reference_reconstruction))
        )

        projection_diff = np.abs(
            actual_projection - reference_projection
        )
        projection_allowed = (
            TOLERANCE_ATOL
            + TOLERANCE_RTOL * np.abs(reference_projection)
        )

        reconstruction_diff = np.abs(
            actual_reconstruction - reference_reconstruction
        )
        reconstruction_allowed = (
            TOLERANCE_ATOL
            + TOLERANCE_RTOL * np.abs(reference_reconstruction)
        )

        max_projection_ratio = max(
            max_projection_ratio,
            float(np.max(projection_diff / projection_allowed))
        )

        max_reconstruction_ratio = max(
            max_reconstruction_ratio,
            float(np.max(reconstruction_diff / reconstruction_allowed))
        )

        projection_failures += int(
            np.count_nonzero(projection_diff > projection_allowed)
        )

        reconstruction_failures += int(
            np.count_nonzero(reconstruction_diff > reconstruction_allowed)
        )

        max_projection_error = max(
            max_projection_error,
            projection_error,
        )
        max_reconstruction_error = max(
            max_reconstruction_error,
            reconstruction_error,
        )

        parity_pass = parity_pass and np.allclose(
            actual_projection,
            reference_projection,
            atol=TOLERANCE_ATOL,
            rtol=TOLERANCE_RTOL,
        )

        parity_pass = parity_pass and np.allclose(
            actual_reconstruction,
            reference_reconstruction,
            atol=TOLERANCE_ATOL,
            rtol=TOLERANCE_RTOL,
        )

    print("Max projection tolerance ratio:", max_projection_ratio)
    print("Max reconstruction tolerance ratio:", max_reconstruction_ratio)
    print("Projection failing values:", projection_failures)
    print("Reconstruction failing values:", reconstruction_failures)

    # Reconstruction MSE in original feature space.
    reconstructed_original = expected_reconstruction[:, :n_features]
    reconstruction_mse = float(
        np.mean((X_test_original - reconstructed_original) ** 2)
    )

    # Generate deterministic golden samples.
    rng = np.random.default_rng(42)
    indices = rng.choice(
        len(X_test),
        size=min(20, len(X_test)),
        replace=False,
    )

    golden_inputs = X_test[indices]
    golden_projection, golden_reconstruction = run_engine(
        interpreter,
        golden_inputs,
        mean,
        safe_scale,
        components,
        mask,
    )

    # Store both outputs together: projection followed by reconstruction.
    golden_outputs = np.concatenate(
        [golden_projection, golden_reconstruction],
        axis=1,
    )

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    np.save(
        GOLDEN_DIR / f"{name}_golden_in.npy",
        golden_inputs.astype(np.float32),
    )
    np.save(
        GOLDEN_DIR / f"{name}_golden_out.npy",
        golden_outputs.astype(np.float32),
    )

    # Load training metadata if available.
    metadata_path = MODEL_DIR / f"{name}.json"
    training_metadata = {}

    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            training_metadata = json.load(f)

    n_components = int(np.count_nonzero(mask))

    metrics = {
        "name": name,
        "date": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "dataset": name.replace("ml5_", ""),
        "settings": {
            "n_features": n_features,
            "n_components": n_components,
            "batch_size": BATCH_SIZE,
            "engine": ENGINE_PATH.name,
            "tolerance_atol": TOLERANCE_ATOL,
            "tolerance_rtol": TOLERANCE_RTOL,
        },
        "explained_variance": float(
            np.sum(arrays["explained_variance"][:n_components])
        ),
        "explained_variance_ratio": float(
            np.sum(arrays["explained_variance_ratio"][:n_components])
        ),
        "test_reconstruction_mse": reconstruction_mse,
        "engine_max_projection_error": max_projection_error,
        "engine_max_reconstruction_error": max_reconstruction_error,
        "engine_parity_pass": bool(parity_pass),
        "golden_samples": len(golden_inputs),
        "training_metadata": training_metadata,
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = METRICS_DIR / f"{name}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    return metrics


def register_artifacts():
    # Register the shared projection engine.
    add_entry(
        file_path=ENGINE_PATH,
        artifact_type="engine",
        inputs=["x", "mean", "scale", "components", "component_mask"],
        outputs=["projection", "reconstruction"],
        preprocessing="PCA centering and scaling",
    )

    # Register all four PCA packs.
    for name in PACK_NAMES:
        pack_path = PACK_DIR / f"{name}.bin"
        sidecar_path = PACK_DIR / f"{name}.json"

        if not pack_path.exists():
            raise FileNotFoundError(pack_path)

        if not sidecar_path.exists():
            raise FileNotFoundError(sidecar_path)

        add_entry(
            file_path=pack_path,
            artifact_type="pack",
            inputs=["x"],
            outputs=["projection", "reconstruction"],
            preprocessing="PCA centering and scaling",
            engine=ENGINE_PATH.name,
        )


def main():
    if not ENGINE_PATH.exists():
        raise FileNotFoundError(ENGINE_PATH)

    interpreter = tf.lite.Interpreter(
        model_path=str(ENGINE_PATH),
        num_threads=4,
    )
    interpreter.allocate_tensors()

    print("Finalizing ML-5 PCA artifacts")
    print("=" * 60)

    all_passed = True

    for name in PACK_NAMES:
        print(f"\n{name}")
        print("-" * 60)

        metrics = calculate_metrics(name, interpreter)

        print(
            "Explained variance ratio:",
            f"{metrics['explained_variance_ratio']:.6f}",
        )
        print(
            "Test reconstruction MSE:",
            f"{metrics['test_reconstruction_mse']:.8f}",
        )
        print(
            "Max projection error:",
            f"{metrics['engine_max_projection_error']:.10f}",
        )
        print(
            "Max reconstruction error:",
            f"{metrics['engine_max_reconstruction_error']:.10f}",
        )
        print("Engine parity:", "PASS" if metrics["engine_parity_pass"] else "FAIL")

        all_passed = all_passed and metrics["engine_parity_pass"]

    if not all_passed:
        raise RuntimeError(
            "Full-test-set engine parity failed. Artifacts were not registered."
        )

    print("\nRegistering artifacts...")
    register_artifacts()

    print("\n" + "=" * 60)
    print("ML-5 FINALIZATION SUMMARY")
    print("=" * 60)
    print("PCA packs:", len(PACK_NAMES))
    print("Metrics files:", len(PACK_NAMES))
    print("Golden input/output pairs:", len(PACK_NAMES))
    print("Manifest:", MANIFEST_PATH)
    print("\nML-5 finalized successfully!")


if __name__ == "__main__":
    main()
