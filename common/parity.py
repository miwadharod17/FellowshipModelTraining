
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = PROJECT_ROOT / "out" / "golden"

SEED = 42
DEFAULT_TOLERANCE = 1e-4
GOLDEN_INPUT_COUNT = 20


# ---------------------------------------------------------
# ML: GOLDEN INPUT SELECTION
# ---------------------------------------------------------

def select_golden_inputs(X, count=GOLDEN_INPUT_COUNT, seed=SEED):
    """Select fixed, reproducible test inputs without replacement."""
    X = np.asarray(X, dtype=np.float32)

    if len(X) < count:
        raise ValueError(
            f"Need at least {count} inputs, got {len(X)}."
        )

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(X), size=count, replace=False)

    return X[indices], indices


# ---------------------------------------------------------
# ML: NUMERICAL COMPARISON
# ---------------------------------------------------------

def calculate_max_error(reference, actual):
    """Calculate maximum absolute numerical difference."""
    reference = np.asarray(reference, dtype=np.float32)
    actual = np.asarray(actual, dtype=np.float32)

    if reference.shape != actual.shape:
        raise ValueError(
            f"Shape mismatch: reference={reference.shape}, "
            f"actual={actual.shape}"
        )

    if not np.all(np.isfinite(reference)):
        raise ValueError("Reference output contains NaN or infinity.")

    if not np.all(np.isfinite(actual)):
        raise ValueError("Engine output contains NaN or infinity.")

    if reference.size == 0:
        raise ValueError("Cannot compare empty outputs.")

    return float(np.max(np.abs(reference - actual)))


def predicted_labels(outputs):
    """
    Convert classifier outputs into predicted class labels.

    Supports:
    - Class probabilities: (samples, classes)
    - Class scores: (samples, classes)
    - Already predicted labels: (samples,)
    """
    outputs = np.asarray(outputs)

    if outputs.ndim == 1:
        return outputs

    if outputs.ndim == 2 and outputs.shape[1] == 1:
        return outputs[:, 0]

    if outputs.ndim == 2:
        return np.argmax(outputs, axis=1)

    raise ValueError(
        f"Unsupported classifier output shape: {outputs.shape}"
    )


def compare(
    reference,
    actual,
    *args,
    tolerance=DEFAULT_TOLERANCE,
    classifier=False,
    label=None,
):
    """
    Compare reference and engine outputs.

    New ML API:
        compare(reference, actual, tolerance=..., classifier=...)

    Legacy DL API:
        compare(reference, actual, tolerance, label)

    The ML API returns a metrics dictionary.
    The legacy DL API returns a boolean.
    """

    legacy_call = len(args) > 0

    if len(args) > 2:
        raise TypeError("compare accepts at most two legacy arguments.")

    if len(args) >= 1:
        tolerance = args[0]

    if len(args) == 2:
        label = args[1]

    if legacy_call:
        if isinstance(classifier, bool):
            pass
        else:
            raise TypeError("Unexpected classifier argument.")

        max_error = calculate_max_error(reference, actual)
        passed = max_error <= tolerance

        print(
            label or "",
            "max difference",
            max_error,
            "PASS" if passed else "FAIL",
        )

        return passed

    reference = np.asarray(reference, dtype=np.float32)
    actual = np.asarray(actual, dtype=np.float32)

    max_error = calculate_max_error(reference, actual)

    result = {
        "max_absolute_error": max_error,
        "tolerance": tolerance,
        "numerical_pass": max_error <= tolerance,
    }

    if classifier:
        ref_labels = predicted_labels(reference)
        actual_labels = predicted_labels(actual)

        if ref_labels.shape != actual_labels.shape:
            raise ValueError("Predicted label shapes do not match.")

        agreement = float(np.mean(ref_labels == actual_labels))

        result["label_agreement"] = agreement
        result["label_pass"] = agreement >= 0.999

    result["passed"] = (
        result["numerical_pass"]
        and result.get("label_pass", True)
    )

    return result


# ---------------------------------------------------------
# ML: GOLDEN FILE MANAGEMENT
# ---------------------------------------------------------

def save_golden(name, inputs, expected_outputs, indices=None):
    """Save reproducible inputs and expected outputs."""
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    input_path = GOLDEN_DIR / f"{name}_golden_in.npy"
    output_path = GOLDEN_DIR / f"{name}_golden_out.npy"

    np.save(input_path, np.asarray(inputs, dtype=np.float32))
    np.save(
        output_path,
        np.asarray(expected_outputs, dtype=np.float32),
    )

    if indices is not None:
        indices_path = GOLDEN_DIR / f"{name}_golden_indices.npy"
        np.save(indices_path, np.asarray(indices, dtype=np.int64))

    return input_path, output_path


def load_golden(name):
    """Load saved golden inputs and expected outputs."""
    input_path = GOLDEN_DIR / f"{name}_golden_in.npy"
    output_path = GOLDEN_DIR / f"{name}_golden_out.npy"

    if not input_path.exists() or not output_path.exists():
        raise FileNotFoundError(f"Golden files missing for {name}")

    return {
        "inputs": np.load(input_path),
        "expected_outputs": np.load(output_path),
    }


# ---------------------------------------------------------
# ML: MODEL PARITY VALIDATION
# ---------------------------------------------------------

def validate_model(
    name,
    X_test,
    reference_fn,
    engine_fn,
    classifier=False,
    tolerance=DEFAULT_TOLERANCE,
):
    """
    Run parity testing using reproducible golden inputs.

    reference_fn and engine_fn must accept a batch and return
    NumPy-compatible outputs.
    """

    inputs, indices = select_golden_inputs(X_test)
    inputs = np.asarray(inputs, dtype=np.float32)

    reference_outputs = np.asarray(
        reference_fn(inputs), dtype=np.float32
    )

    engine_outputs = np.asarray(
        engine_fn(inputs), dtype=np.float32
    )

    result = compare(
        reference_outputs,
        engine_outputs,
        tolerance=tolerance,
        classifier=classifier,
    )

    golden_path = save_golden(
        name,
        inputs,
        reference_outputs,
        indices,
    )

    result["name"] = name
    result["golden_file"] = str(golden_path)
    result["number_of_inputs"] = len(inputs)

    print(f"\nParity report: {name}")
    print("-" * 45)
    print("Inputs:", len(inputs))
    print("Maximum absolute error:", result["max_absolute_error"])
    print(
        "Numerical check:",
        "PASS" if result["numerical_pass"] else "FAIL",
    )

    if classifier:
        print(
            "Label agreement:",
            f"{result['label_agreement'] * 100:.3f}%",
        )
        print(
            "Label check:",
            "PASS" if result["label_pass"] else "FAIL",
        )

    print("Overall:", "PASS" if result["passed"] else "FAIL")
    print("Golden file:", golden_path)

    return result


# ---------------------------------------------------------
# LEGACY DL: TFLITE INFERENCE HELPERS
# ---------------------------------------------------------

def run_tflite_keras(path, x):
    """
    Run a TFLite model using its ordinary input/output tensors.

    TensorFlow is imported lazily to keep ML-only imports lightweight.
    """
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if len(input_details) != 1:
        raise ValueError(
            f"Expected one TFLite input, found {len(input_details)}."
        )

    x = np.asarray(x, dtype=input_details[0]["dtype"])
    expected_shape = tuple(input_details[0]["shape"])

    if tuple(x.shape) != expected_shape:
        interpreter.resize_tensor_input(
            input_details[0]["index"],
            x.shape,
            strict=False,
        )
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()

    return [
        interpreter.get_tensor(detail["index"])
        for detail in output_details
    ]


def run_tflite_engine(path, **inputs):
    """
    Run a TFLite signature-based engine.

    Inputs are supplied by signature name.
    """
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()

    runner = interpreter.get_signature_runner()

    return runner(
        **{
            key: np.asarray(value, dtype=np.float32)
            for key, value in inputs.items()
        }
    )


# ---------------------------------------------------------
# LEGACY DL: PARITY AND GOLDEN FILE GENERATION
# ---------------------------------------------------------

def parity_and_golden(
    keras_model,
    tflite_path,
    x20,
    name,
    fp16=False,
    classifier=False,
    golden_dir="out/golden",
):
    """
    Compare a Keras model with its TFLite export.

    Preserves the legacy DL5/DL6/DL7 API.

    Saves:
        name_golden_in.npy
        name_golden_out.npy

    Multiple-output models save:
        name_golden_out_0.npy
        name_golden_out_1.npy
        ...
    """

    x20 = np.asarray(x20, dtype=np.float32)

    if len(x20) == 0:
        raise ValueError("Cannot run parity on an empty input set.")

    tolerance = 1e-2 if fp16 else 1e-4

    golden_dir = Path(golden_dir)

    if not golden_dir.is_absolute():
        golden_dir = PROJECT_ROOT / golden_dir

    golden_dir.mkdir(parents=True, exist_ok=True)

    input_path = golden_dir / f"{name}_golden_in.npy"
    np.save(input_path, x20)

    all_outputs = []
    ok = True
    agreement_count = 0

    for i in range(len(x20)):
        xi = x20[i:i + 1]

        reference = keras_model(xi, training=False)

        if isinstance(reference, (list, tuple)):
            reference = list(reference)
        else:
            reference = [reference]

        reference = [
            np.asarray(output)
            for output in reference
        ]

        actual = run_tflite_keras(tflite_path, xi)

        if len(reference) != len(actual):
            raise ValueError(
                f"{name}: output count mismatch. "
                f"Keras={len(reference)}, TFLite={len(actual)}"
            )

        for k, (ref, got) in enumerate(zip(reference, actual)):
            result = compare(
                ref,
                got,
                tolerance,
                f"{name}[{i}] output[{k}]",
            )
            ok = bool(ok and result)

        if classifier:
            agreement_count += int(
                np.argmax(reference[0])
                == np.argmax(actual[0])
            )

        all_outputs.append(actual)

    if classifier:
        agreement = agreement_count / len(x20)

        print(name, "label agreement", agreement)

        ok = bool(ok and agreement >= 0.999)

    output_count = len(all_outputs[0])

    for k in range(output_count):
        suffix = "" if output_count == 1 else f"_{k}"

        output_path = (
            golden_dir / f"{name}_golden_out{suffix}.npy"
        )

        combined = np.concatenate(
            [outputs[k] for outputs in all_outputs],
            axis=0,
        )

        np.save(output_path, combined)

    print(
        f"{name}:",
        "PASS" if ok else "FAIL",
    )

    return bool(ok)
