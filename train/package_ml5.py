
import sys
from pathlib import Path
import json

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.packs import write_pack

MODEL_DIR = PROJECT_ROOT / "out" / "pca_models"
PACK_DIR = PROJECT_ROOT / "out" / "packs"

MAX_FEATURES = 784
MAX_COMPONENTS = 784

PACK_NAMES = [
    "ml5_wine_scaled",
    "ml5_wine_unscaled",
    "ml5_digits8_centered",
    "ml5_mnist_pca32",
]


def create_fixed_size_pack(name):
    model_path = MODEL_DIR / f"{name}.npz"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing PCA model: {model_path}")

    model = np.load(model_path)

    mean = model["mean"].astype(np.float32)
    scale = model["scale"].astype(np.float32)
    components = model["components"].astype(np.float32)
    explained_variance = model["explained_variance"].astype(np.float32)
    explained_variance_ratio = model["explained_variance_ratio"].astype(np.float32)

    n_features = len(mean)
    n_components = components.shape[0]

    if n_features > MAX_FEATURES:
        raise ValueError(f"{name}: feature count exceeds {MAX_FEATURES}")

    if n_components > MAX_COMPONENTS:
        raise ValueError(f"{name}: component count exceeds {MAX_COMPONENTS}")

    if components.shape[1] != n_features:
        raise ValueError(f"{name}: inconsistent component dimensions")

    if len(scale) != n_features:
        raise ValueError(f"{name}: invalid scale dimensions")

    if not np.all(np.isfinite(mean)):
        raise ValueError(f"{name}: mean contains non-finite values")

    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError(f"{name}: invalid scale values")

    # Fixed-size engine arrays.
    padded_mean = np.zeros(MAX_FEATURES, dtype=np.float32)
    padded_mean[:n_features] = mean

    padded_scale = np.ones(MAX_FEATURES, dtype=np.float32)
    padded_scale[:n_features] = scale

    padded_components = np.zeros(
        (MAX_COMPONENTS, MAX_FEATURES),
        dtype=np.float32,
    )
    padded_components[:n_components, :n_features] = components

    # Initially enable all trained components.
    component_mask = np.zeros(MAX_COMPONENTS, dtype=np.float32)
    component_mask[:n_components] = 1.0

    padded_variance = np.zeros(MAX_COMPONENTS, dtype=np.float32)
    padded_variance[:n_components] = explained_variance

    padded_variance_ratio = np.zeros(MAX_COMPONENTS, dtype=np.float32)
    padded_variance_ratio[:n_components] = explained_variance_ratio

    arrays = {
        "mean": padded_mean,
        "scale": padded_scale,
        "components": padded_components,
        "component_mask": component_mask,
        "explained_variance": padded_variance,
        "explained_variance_ratio": padded_variance_ratio,
    }

    for key, value in arrays.items():
        if value.dtype != np.float32:
            raise TypeError(f"{name}: {key} is not float32")

    metadata = {
        "name": name,
        "dataset": name.replace("ml5_", ""),
        "n_features": int(n_features),
        "n_components": int(n_components),
        "max_features": MAX_FEATURES,
        "max_components": MAX_COMPONENTS,
        "preprocessing": (
            "StandardScaler" if name == "ml5_wine_scaled"
            else "Center only"
        ),
        "component_order": "Descending explained variance",
        "sign_convention": "Largest absolute loading is positive",
        "engine": "engine_projection_b2500.tflite",
    }

    prefix = PACK_DIR / name
    write_pack(prefix, arrays, meta=metadata)

    print(f"\n{name}")
    print("-" * 50)
    print("Features:", n_features)
    print("Components:", n_components)

    for key, value in arrays.items():
        print(f"{key:30} {value.shape} {value.dtype}")

    print("Pack saved:", prefix)


def main():
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    for name in PACK_NAMES:
        create_fixed_size_pack(name)

    print("\nAll four ML-5 packs generated successfully.")


if __name__ == "__main__":
    main()
