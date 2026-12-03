
import os
from pathlib import Path

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAX_FEATURES = 784
MAX_COMPONENTS = 784

BATCH_SIZES = [1, 2500]


def build_tflite_function(batch):
    """
    Build a generic PCA projection and reconstruction engine.

    Inputs:
        x                 : [batch, 784]
        mean              : [784]
        scale             : [784]
        components        : [784, 784]
        component_mask    : [784]

    Outputs:
        projection        : [batch, 784]
        reconstruction    : [batch, 784]

    All tensors use float32.
    """

    @tf.function(input_signature=[
        tf.TensorSpec(
            [batch, MAX_FEATURES],
            tf.float32,
            name="x"
        ),

        tf.TensorSpec(
            [MAX_FEATURES],
            tf.float32,
            name="mean"
        ),

        tf.TensorSpec(
            [MAX_FEATURES],
            tf.float32,
            name="scale"
        ),

        tf.TensorSpec(
            [MAX_COMPONENTS, MAX_FEATURES],
            tf.float32,
            name="components"
        ),

        tf.TensorSpec(
            [MAX_COMPONENTS],
            tf.float32,
            name="component_mask"
        ),
    ])
    def project_and_reconstruct(
        x,
        mean,
        scale,
        components,
        component_mask
    ):

        # Avoid division by zero for constant features.
        safe_scale = tf.where(
            tf.abs(scale) > 1e-12,
            scale,
            tf.ones_like(scale)
        )

        # Standardize input.
        x_scaled = (x - mean) / safe_scale

        # Project onto principal components.
        # components has shape [784, 784].
        projection = tf.matmul(
            x_scaled,
            components,
            transpose_b=True
        )

        # Apply component mask.
        masked_projection = (
            projection * component_mask
        )

        # Reconstruct standardized input.
        reconstructed_scaled = tf.matmul(
            masked_projection,
            components
        )

        # Undo preprocessing.
        reconstruction = (
            reconstructed_scaled * safe_scale + mean
        )

        return {
            "projection": projection,
            "reconstruction": reconstruction
        }

    return project_and_reconstruct


def main():

    model_dir = PROJECT_ROOT / "out" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Build both required batch sizes.
    for batch in BATCH_SIZES:

        print(f"\nBuilding projection engine: batch={batch}")

        fn = build_tflite_function(batch)

        concrete = fn.get_concrete_function()

        converter = (
            tf.lite.TFLiteConverter
            .from_concrete_functions([concrete])
        )

        tflite_model = converter.convert()

        output_path = (
            model_dir / f"engine_projection_b{batch}.tflite"
        )

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        print(f"Engine written: {output_path}")
        print(f"Model size: {len(tflite_model):,} bytes")


if __name__ == "__main__":
    main()