import sys
from pathlib import Path
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import (
    SEED,
    wine,
    digits8,
    load_train_test_split,
    mnist_standard_split,
)

OUT_DIR = PROJECT_ROOT / "out" / "pca_models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def apply_sign_convention(components):
    """Make the largest absolute loading in each component positive."""
    components = components.copy()

    for i in range(components.shape[0]):
        largest_index = np.argmax(np.abs(components[i]))

        if components[i, largest_index] < 0:
            components[i] *= -1

    return components

def fit_pca(
    name,
    X_train,
    X_test,
    standardize=False,
    n_components=None,
    preprocessing="center",
):
    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    if standardize:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        mean = scaler.mean_.astype(np.float32)
        scale = scaler.scale_.astype(np.float32)

    else:
        mean = X_train.mean(axis=0).astype(np.float32)
        scale = np.ones(X_train.shape[1], dtype=np.float32)

        X_train_scaled = X_train - mean
        X_test_scaled = X_test - mean

    n_components = n_components or min(X_train.shape)

    pca = PCA(
        n_components=n_components,
        svd_solver="full",
        random_state=SEED,
    )

    pca.fit(X_train_scaled)

    components = apply_sign_convention(
        pca.components_.astype(np.float32)
    )

    # Transform and reconstruct using sign-corrected components.
    train_projection = X_train_scaled @ components.T
    test_projection = X_test_scaled @ components.T

    train_reconstruction = train_projection @ components
    test_reconstruction = test_projection @ components

    train_mse = float(
        np.mean((X_train_scaled - train_reconstruction) ** 2)
    )

    test_mse = float(
        np.mean((X_test_scaled - test_reconstruction) ** 2)
    )

    explained_variance = pca.explained_variance_.astype(np.float32)

    explained_variance_ratio = (
        pca.explained_variance_ratio_.astype(np.float32)
    )

    result = {
        "name": name,
        "mean": mean,
        "scale": scale,
        "components": components,
        "explained_variance": explained_variance,
        "explained_variance_ratio": explained_variance_ratio,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "n_components": int(n_components),
        "standardized": bool(standardize),
        "preprocessing": preprocessing,
        "seed": SEED,
    }

    print(f"\n{name}")
    print("-" * 55)
    print("Train samples:", len(X_train))
    print("Test samples:", len(X_test))
    print("Features:", X_train.shape[1])
    print("Components:", n_components)
    print("Preprocessing:", preprocessing)
    print("Explained variance ratio:", explained_variance_ratio.sum())
    print("Train reconstruction MSE:", train_mse)
    print("Test reconstruction MSE:", test_mse)

    return result

def save_result(result):
    name = result["name"]

    arrays = {
        key: value
        for key, value in result.items()
        if isinstance(value, np.ndarray)
    }

    np.savez_compressed(
        OUT_DIR / f"{name}.npz",
        **arrays,
    )

    metadata = {
        key: value
        for key, value in result.items()
        if not isinstance(value, np.ndarray)
    }

    with open(OUT_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

def main():
    results = []

    # 1. Wine: standardized
    X, y = wine()
    X_train, X_test, _, _ = load_train_test_split("wine", X, y)

    results.append(
        fit_pca(
            "ml5_wine_scaled",
            X_train,
            X_test,
            standardize=True,
            preprocessing="standard_scaler",
        )
    )

    # 2. Wine: unscaled, but centered
    results.append(
        fit_pca(
            "ml5_wine_unscaled",
            X_train,
            X_test,
            standardize=False,
            preprocessing="center_only",
        )
    )

    # 3. Digits8: centered
    X, y = digits8()
    X_train, X_test, _, _ = load_train_test_split("digits8", X, y)

    results.append(
        fit_pca(
            "ml5_digits8_centered",
            X_train,
            X_test,
            standardize=False,
            preprocessing="center_only",
        )
    )

    # 4. MNIST: first 32 components
    X_train, y_train, X_val, y_val, X_test, y_test = (
        mnist_standard_split()
    )

    # Flatten and normalize all three splits.
    X_train = (
        X_train.reshape(len(X_train), -1).astype(np.float32) / 255.0
    )
    X_val = (
        X_val.reshape(len(X_val), -1).astype(np.float32) / 255.0
    )
    X_test = (
        X_test.reshape(len(X_test), -1).astype(np.float32) / 255.0
    )

    print("\nMNIST shapes after flattening and normalization:")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)
    print("Pixel range:", float(X_train.min()), float(X_train.max()))

    results.append(
        fit_pca(
            "ml5_mnist_pca32",
            X_train,
            X_test,
            standardize=False,
            n_components=32,
            preprocessing="center_only; pixel_normalization=divide_by_255",
        )
    )

    for result in results:
        save_result(result)

    print("\nAll four PCA models trained successfully.")
    print("Saved models to:", OUT_DIR)

if __name__ == "__main__":
    main()