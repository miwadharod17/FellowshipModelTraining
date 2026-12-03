from pathlib import Path

import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_wine,
    make_moons,
)
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"


def set_seed(seed=SEED):
    """Set random seeds used by the project."""
    np.random.seed(seed)

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


# --------------------------------------------------
# Dataset loaders
# Each function returns (X, y).
# No automatic feature scaling is performed.
# --------------------------------------------------

def moons_main():
    """
    Two-moons dataset:
    300 samples, noise = 0.25.
    """
    X, y = make_moons(
        n_samples=300,
        noise=0.25,
        random_state=SEED,
    )

    return X.astype(np.float32), y.astype(np.int64)


def wine():
    """UCI Wine dataset provided by scikit-learn."""
    dataset = load_wine()

    return (
        dataset.data.astype(np.float32),
        dataset.target.astype(np.int64),
    )


def digits8():
    """Scikit-learn 8x8 handwritten digits dataset."""
    dataset = load_digits()

    X = dataset.images.reshape(len(dataset.images), -1)

    return (
        X.astype(np.float32),
        dataset.target.astype(np.int64),
    )


def breast_cancer():
    """
    Breast Cancer dataset using only the 10 mean features.
    """
    dataset = load_breast_cancer()

    selected = [
        i for i, name in enumerate(dataset.feature_names)
        if name.startswith("mean ")
    ]

    X = dataset.data[:, selected]

    return (
        X.astype(np.float32),
        dataset.target.astype(np.int64),
    )


def mnist():
    """
    MNIST dataset.

    Returns raw uint8 images:
    X_train: 60,000 images
    X_test: 10,000 images

    The standard 55k/5k/10k split is created separately.
    """
    from tensorflow.keras.datasets import mnist as keras_mnist

    (X_train, y_train), (X_test, y_test) = (
        keras_mnist.load_data()
    )

    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)

    return X, y.astype(np.int64)


# --------------------------------------------------
# Reusable train/test split
# --------------------------------------------------

def get_split_indices(
    dataset_name,
    X,
    y,
    test_size=0.30,
    seed=SEED,
):
    """
    Create a stratified split once and save its indices.

    Future calls load the same indices rather than
    generating a new split.
    """
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    split_path = SPLITS_DIR / f"{dataset_name}_indices.npz"

    X = np.asarray(X)
    y = np.asarray(y)

    if len(X) != len(y):
        raise ValueError("X and y must have equal lengths.")

    if split_path.exists():
        with np.load(split_path) as saved:
            train_idx = saved["train_idx"].copy()
            test_idx = saved["test_idx"].copy()
            saved_n = int(saved["n_samples"])

        if saved_n != len(X):
            raise ValueError(
                f"Saved split for {dataset_name} has "
                f"{saved_n} samples, but current dataset "
                f"has {len(X)} samples."
            )

        if (
            np.any(train_idx < 0)
            or np.any(test_idx < 0)
            or np.any(train_idx >= len(X))
            or np.any(test_idx >= len(X))
        ):
            raise ValueError("Saved split contains invalid indices.")

        return train_idx, test_idx

    indices = np.arange(len(X))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    np.savez_compressed(
        split_path,
        train_idx=train_idx,
        test_idx=test_idx,
        n_samples=len(X),
        seed=seed,
        test_size=test_size,
    )

    return train_idx, test_idx


def load_train_test_split(dataset_name, X, y):
    """
    Return X_train, X_test, y_train, y_test
    using the persistent split.
    """
    train_idx, test_idx = get_split_indices(
        dataset_name,
        X,
        y,
    )

    return (
        X[train_idx],
        X[test_idx],
        y[train_idx],
        y[test_idx],
    )


# --------------------------------------------------
# MNIST standard split
# --------------------------------------------------

def mnist_standard_split():
    """
    Standard MNIST split:
    55,000 train / 5,000 validation / 10,000 test.

    Images remain uint8; normalize in the experiment
    that explicitly requires scaling.
    """
    X, y = mnist()

    return (
        X[:55000],
        y[:55000],
        X[55000:60000],
        y[55000:60000],
        X[60000:],
        y[60000:],
    )
