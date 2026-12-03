
import numpy as np

from sklearn.tree import DecisionTreeClassifier

from common.data import moons_main, load_train_test_split
from common.parity import validate_model


# Load dataset
X, y = moons_main()

X_train, X_test, y_train, y_test = load_train_test_split(
    "moons_main",
    X,
    y,
)

# Train reference model
model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42,
)

model.fit(X_train, y_train)


# Reference prediction function
def reference_fn(x):
    return model.predict_proba(x)


# Temporary engine function:
# Uses the same model to test the parity utility.
def engine_fn(x):
    return model.predict_proba(x)


# Run parity test
result = validate_model(
    name="test_decision_tree",
    X_test=X_test,
    reference_fn=reference_fn,
    engine_fn=engine_fn,
    classifier=True,
)

assert result["passed"], "Parity test failed!"

print("\nParity infrastructure test passed!")
