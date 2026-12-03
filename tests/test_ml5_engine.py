
import sys
import json
from pathlib import Path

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


PACK_DIR = ROOT / "out" / "packs"
ENGINE_PATH = ROOT / "out" / "models" / "engine_projection_b2500.tflite"

BATCH_SIZE = 2500
MAX_FEATURES = 784
TOLERANCE = 1e-4

PACK_NAMES = [
    "ml5_wine_scaled",
    "ml5_wine_unscaled",
    "ml5_digits8_centered",
    "ml5_mnist_pca32",
]


def load_test_data(name):
    """Load the same deterministic test split used during PCA training."""

    if name in ("ml5_wine_scaled", "ml5_wine_unscaled"):
        X, y = wine()
        _, X_test, _, _ = load_train_test_split("wine", X, y)

    elif name == "ml5_digits8_centered":
        X, y = digits8()
        _, X_test, _, _ = load_train_test_split("digits8", X, y)

    elif name == "ml5_mnist_pca32":
        _, _, _, _, X_test, _ = mnist_standard_split()
        X_test = X_test.reshape(len(X_test), -1)

    else:
        raise ValueError(f"Unknown dataset: {name}")

    return np.asarray(X_test, dtype=np.float32)


def load_pack_arrays(name):
    prefix = PACK_DIR / name
    loaded = read_pack(prefix)

    # Support either a direct array dictionary or (arrays, metadata).
    if isinstance(loaded, tuple):
        arrays = loaded[0]
    else:
        arrays = loaded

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
    """Run the fixed batch-2500 projection engine."""

    x_batch = np.zeros((BATCH_SIZE, MAX_FEATURES), dtype=np.float32)
    x_batch[:len(x)] = x

    input_values = {
        0: x_batch,
        1: mean,
        2: scale,
        3: components,
        4: mask,
    }

    for index, value in input_values.items():
        interpreter.set_tensor(index, value)

    interpreter.invoke()

    # Output order follows the engine function's return order:
    # projection first, reconstruction second.
    projection = interpreter.get_tensor(12)[:len(x)]
    reconstruction = interpreter.get_tensor(16)[:len(x)]

    return projection, reconstruction


def max_error(actual, expected):
    return float(np.max(np.abs(actual - expected)))

def numerical_pass(actual, expected):
    return np.allclose(
        actual,
        expected,
        atol=1e-4,
        rtol=1e-4
    )

def validate_pack(interpreter, name):
    print(f"\n{name}")
    print("-" * 60)

    arrays = load_pack_arrays(name)

    mean = arrays["mean"]
    scale = arrays["scale"]
    components = arrays["components"]
    component_mask = arrays["component_mask"]

    X_test = load_test_data(name)

    if X_test.shape[1] > MAX_FEATURES:
        raise ValueError("Dataset has more than 784 features.")

    # Pad small datasets to the engine's fixed 784-feature input.
    X = np.zeros((len(X_test), MAX_FEATURES), dtype=np.float32)
    X[:, :X_test.shape[1]] = X_test

    # Use 20 deterministic test samples.
    rng = np.random.default_rng(42)
    indices = rng.choice(len(X), size=min(20, len(X)), replace=False)
    x = X[indices]

    safe_scale = np.where(np.abs(scale) < 1e-12, 1.0, scale)
    x_scaled = (x - mean) / safe_scale

    # Full-component reference.
    expected_projection = x_scaled @ components.T

    full_mask = component_mask.copy()
    actual_projection, actual_reconstruction = run_engine(
        interpreter, x, mean, safe_scale, components, full_mask
    )

    expected_reconstruction_scaled = (
        expected_projection * full_mask
    ) @ components

    expected_reconstruction = (
        expected_reconstruction_scaled * safe_scale + mean
    )

    projection_error = max_error(
        actual_projection, expected_projection
    )
    reconstruction_error = max_error(
        actual_reconstruction, expected_reconstruction
    )

    print(f"Test samples:             {len(x)}")
    print(f"Projection max error:     {projection_error:.10f}")
    print(f"Reconstruction max error: {reconstruction_error:.10f}")

    print(
        f"Projection max relative error:     "
        f"{max_relative_error(actual_projection, expected_projection):.10e}"
    )
    print(
        f"Reconstruction max relative error: "
        f"{max_relative_error(actual_reconstruction, expected_reconstruction):.10e}"
    )

    # Reduced-component reconstruction.
    n_components = int(np.count_nonzero(component_mask))
    k = min(2, n_components)

    reduced_mask = np.zeros(MAX_FEATURES, dtype=np.float32)
    reduced_mask[:k] = 1.0

    _, reduced_reconstruction = run_engine(
        interpreter, x, mean, safe_scale, components, reduced_mask
    )

    expected_reduced_scaled = (
        expected_projection * reduced_mask
    ) @ components

    expected_reduced = expected_reduced_scaled * safe_scale + mean

    reduced_error = max_error(
        reduced_reconstruction, expected_reduced
    )

    print(f"{k}-component reconstruction error: {reduced_error:.10f}")

    passed = (
        numerical_pass(actual_projection, expected_projection)
        and numerical_pass(actual_reconstruction, expected_reconstruction)
        and numerical_pass(reduced_reconstruction, expected_reduced)
    )

    print("Result:", "PASS" if passed else "FAIL")

    return passed

def max_relative_error(actual, expected):
    denominator = np.maximum(np.abs(expected), 1e-8)
    return float(np.max(np.abs(actual - expected) / denominator))

def main():
    if not ENGINE_PATH.exists():
        raise FileNotFoundError(f"Engine not found: {ENGINE_PATH}")

    interpreter = tf.lite.Interpreter(
        model_path=str(ENGINE_PATH),
        num_threads=4,
    )
    interpreter.allocate_tensors()

    print("Engine:", ENGINE_PATH.name)
    print("Input tensors:")
    for detail in interpreter.get_input_details():
        print(detail["index"], detail["name"], detail["shape"])

    print("Output tensors:")
    for detail in interpreter.get_output_details():
        print(detail["index"], detail["name"], detail["shape"])

    results = {}

    for name in PACK_NAMES:
        results[name] = validate_pack(interpreter, name)

    print("\n" + "=" * 60)
    print("ML-5 ENGINE VALIDATION SUMMARY")
    print("=" * 60)

    for name, passed in results.items():
        print(f"{name:<30} {'PASS' if passed else 'FAIL'}")

    if not all(results.values()):
        raise RuntimeError("One or more ML-5 engine tests failed.")

    print("\nAll four ML-5 engine tests passed!")


if __name__ == "__main__":
    main()
