
import numpy as np
import tensorflow as tf

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


SEED = 42
BATCH_SIZES = [1, 2500]
MAX_FEATURES = 784
MAX_COMPONENTS = 784
TOLERANCE = 1e-4



def load_engine(batch):
    path = f"out/models/engine_projection_b{batch}.tflite"

    interpreter = tf.lite.Interpreter(
        model_path=path
    )
    interpreter.allocate_tensors()

    input_details = {
        item["name"]: item
        for item in interpreter.get_input_details()
    }

    output_details = interpreter.get_output_details()

    return interpreter, input_details, output_details


def run_engine(interpreter, input_details, output_details,
               x, mean, scale, components, component_mask):

    inputs = {
        "x": x,
        "mean": mean,
        "scale": scale,
        "components": components,
        "component_mask": component_mask
    }

    for name, value in inputs.items():
        index = input_details[name]["index"]
        interpreter.set_tensor(index, value.astype(np.float32))

    interpreter.invoke()

    # The converter exports projection first and reconstruction second.
    outputs = [
        interpreter.get_tensor(item["index"])
        for item in output_details
    ]

    return {
        "projection": outputs[0],
        "reconstruction": outputs[1]
    }


def pad_pca_parameters(scaler, pca):
    mean = np.zeros(MAX_FEATURES, dtype=np.float32)
    scale = np.ones(MAX_FEATURES, dtype=np.float32)

    components = np.zeros(
        (MAX_COMPONENTS, MAX_FEATURES),
        dtype=np.float32
    )

    mask = np.zeros(MAX_COMPONENTS, dtype=np.float32)

    n_features = scaler.mean_.shape[0]
    n_components = pca.components_.shape[0]

    mean[:n_features] = scaler.mean_
    scale[:n_features] = scaler.scale_

    components[:n_components, :n_features] = (
        pca.components_
    )

    mask[:n_components] = 1.0

    return mean, scale, components, mask


def run_test(batch):
    rng = np.random.default_rng(SEED)

    # Create reproducible synthetic data.
    X = rng.normal(size=(2500, 4)).astype(np.float32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=4, random_state=SEED)
    pca.fit(X_scaled)

    mean, scale, components, mask = (
        pad_pca_parameters(scaler, pca)
    )

    # Reference outputs.
    reference_projection = pca.transform(X_scaled)

    reference_reconstruction_scaled = pca.inverse_transform(
        reference_projection
    )

    reference_reconstruction = scaler.inverse_transform(
        reference_reconstruction_scaled
    )

    # Pad input to fixed engine dimensions.
    X_padded = np.zeros(
        (batch, MAX_FEATURES),
        dtype=np.float32
    )

    count = min(batch, len(X))
    X_padded[:count, :4] = X[:count]

    interpreter, input_details, output_details = load_engine(batch)

    result = run_engine(
        interpreter,
        input_details,
        output_details,
        X_padded,
        mean,
        scale,
        components,
        mask
    )

    projection = result["projection"]
    reconstruction = result["reconstruction"]

    assert projection.dtype == np.float32
    assert reconstruction.dtype == np.float32

    # Compare only real samples and real features.
    projection_error = np.max(
        np.abs(
            projection[:count, :4]
            - reference_projection[:count]
        )
    )

    reconstruction_error = np.max(
        np.abs(
            reconstruction[:count, :4]
            - reference_reconstruction[:count]
        )
    )

    print(f"\nBatch size: {batch}")
    print(f"Projection max error: {projection_error:.8f}")
    print(f"Reconstruction max error: {reconstruction_error:.8f}")

    assert projection_error <= TOLERANCE
    assert reconstruction_error <= TOLERANCE

    print("Full PCA parity: PASS")

    # Test component masking: retain only first 2 PCs.
    mask_2 = mask.copy()
    mask_2[2:] = 0.0

    result_2 = run_engine(
        interpreter,
        input_details,
        output_details,
        X_padded,
        mean,
        scale,
        components,
        mask_2
    )

    reference_2 = pca.inverse_transform(
        np.pad(
            reference_projection[:count, :2],
            ((0, 0), (0, 2))
        )
    )

    reference_2 = scaler.inverse_transform(reference_2)

    masking_error = np.max(
        np.abs(
            result_2["reconstruction"][:count, :4]
            - reference_2
        )
    )

    print(f"2-component reconstruction error: {masking_error:.8f}")

    assert masking_error <= TOLERANCE

    print("Component masking parity: PASS")


def main():
    for batch in BATCH_SIZES:
        run_test(batch)

    print("\nAll projection engine tests passed!")


if __name__ == "__main__":
    main()
