
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from common.data import breast_cancer, load_train_test_split
from common.tree_pack import tree_to_arrays


# 1. Load dataset and persistent split
X, y = breast_cancer()

X_train, X_test, y_train, y_test = load_train_test_split(
    "breast_cancer", X, y
)

# 2. Train reference decision tree
clf = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=12,
    min_samples_leaf=5,
    random_state=42
)
clf.fit(X_train, y_train)

# 3. Get sklearn pruning path
sklearn_path = clf.cost_complexity_pruning_path(
    X_train, y_train
)

sklearn_alphas = np.unique(
    np.round(sklearn_path.ccp_alphas, 10)
)
sklearn_nonzero = sklearn_alphas[sklearn_alphas > 0]

# 4. Get our effective alphas
arrays, meta = tree_to_arrays(clf)

node_count = meta["node_count"]
our_alphas = arrays["effective_alpha"][:node_count]

our_alphas = our_alphas[our_alphas >= 0]
our_alphas = np.unique(np.round(our_alphas, 10))

# 5. Compare
print("\nDataset: breast_cancer")
print("Criterion: entropy")
print("Min samples leaf: 5")
print("Max depth:", meta["max_depth"])

print("\nSklearn non-zero alphas:")
print(sklearn_nonzero)

print("\nOur effective alphas:")
print(our_alphas)

print("\nComparison:")
print("Sklearn alpha count:", len(sklearn_nonzero))
print("Our alpha count:", len(our_alphas))

if len(sklearn_nonzero) != len(our_alphas):
    print("\nFAIL: Different number of pruning alphas.")

elif np.allclose(
    sklearn_nonzero,
    our_alphas,
    atol=1e-7,
    rtol=1e-6
):
    print("\nPASS: Effective pruning alphas match sklearn.")

else:
    print("\nFAIL: Pruning alpha values differ.")

    for i, (expected, actual) in enumerate(
        zip(sklearn_nonzero, our_alphas)
    ):
        print(
            f"{i}: sklearn={expected:.12f}, "
            f"ours={actual:.12f}, "
            f"diff={abs(expected - actual):.12e}"
        )
