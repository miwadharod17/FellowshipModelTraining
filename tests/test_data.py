
from common.data import (
    SEED,
    moons_main,
    wine,
    digits8,
    breast_cancer,
    load_train_test_split,
)

print("Seed:", SEED)

datasets = {
    "moons_main": moons_main(),
    "wine": wine(),
    "digits8": digits8(),
    "breast_cancer": breast_cancer(),
}

for name, (X, y) in datasets.items():
    X_train, X_test, y_train, y_test = load_train_test_split(
        name, X, y
    )

    print(f"\n{name}")
    print("Full dataset:", X.shape)
    print("Train:", X_train.shape)
    print("Test:", X_test.shape)
    print("Classes:", sorted(set(y.tolist())))

print("\nAll dataset checks completed.")
