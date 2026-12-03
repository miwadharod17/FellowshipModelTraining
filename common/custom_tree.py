
import numpy as np


def gini_impurity(y):
    if len(y) == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    return float(1.0 - np.sum(probabilities ** 2))


def entropy_impurity(y):
    if len(y) == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    return float(-np.sum(probabilities * np.log2(probabilities)))


def split_information(left_size, right_size):
    total = left_size + right_size

    if total == 0:
        return 0.0

    probabilities = np.array(
        [left_size / total, right_size / total],
        dtype=np.float64,
    )

    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


class CustomDecisionTree:
    def __init__(
        self,
        criterion="gini",
        max_depth=12,
        min_samples_leaf=1,
    ):
        if criterion not in {"gini", "entropy", "gain_ratio"}:
            raise ValueError(f"Unsupported criterion: {criterion}")

        if max_depth < 0:
            raise ValueError("max_depth must be non-negative.")

        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1.")

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

        self.nodes = []
        self.classes_ = None
        self.n_features_in_ = None

    def _impurity(self, y):
        if self.criterion == "gini":
            return gini_impurity(y)

        return entropy_impurity(y)

    def _best_split(self, X, y):
        parent_impurity = self._impurity(y)
        best_score = -np.inf
        best_split = None

        n_samples, n_features = X.shape

        for feature in range(n_features):
            values = np.unique(X[:, feature])

            if len(values) < 2:
                continue

            thresholds = (values[:-1] + values[1:]) / 2.0

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                left_size = int(np.sum(left_mask))
                right_size = n_samples - left_size

                if (
                    left_size < self.min_samples_leaf
                    or right_size < self.min_samples_leaf
                ):
                    continue

                y_left = y[left_mask]
                y_right = y[right_mask]

                weighted_impurity = (
                    left_size * self._impurity(y_left)
                    + right_size * self._impurity(y_right)
                ) / n_samples

                information_gain = parent_impurity - weighted_impurity

                if self.criterion == "gain_ratio":
                    split_info = split_information(
                        left_size, right_size
                    )

                    if split_info <= 0:
                        continue

                    score = information_gain / split_info
                else:
                    score = information_gain

                if score > best_score:
                    best_score = score
                    best_split = (
                        feature,
                        float(threshold),
                        left_mask,
                        right_mask,
                    )

        if best_split is None or best_score <= 1e-12:
            return None

        return best_split

    def _build(self, X, y, depth):
        node_id = len(self.nodes)

        classes, counts = np.unique(y, return_counts=True)
        class_counts = np.zeros(len(self.classes_), dtype=np.float64)

        for label, count in zip(classes, counts):
            class_index = np.searchsorted(self.classes_, label)
            class_counts[class_index] = count

        node = {
            "feature": -1,
            "threshold": 0.0,
            "left": -1,
            "right": -1,
            "class_counts": class_counts,
            "depth": depth,
            "sample_count": len(y),
            "impurity": self._impurity(y),
        }

        self.nodes.append(node)

        # Stop if the node is pure or has reached maximum depth.
        if (
            len(classes) == 1
            or depth >= self.max_depth
            or len(y) < 2 * self.min_samples_leaf
        ):
            return node_id

        split = self._best_split(X, y)

        if split is None:
            return node_id

        feature, threshold, left_mask, right_mask = split

        self.nodes[node_id]["feature"] = feature
        self.nodes[node_id]["threshold"] = threshold

        left_id = self._build(
            X[left_mask], y[left_mask], depth + 1
        )
        right_id = self._build(
            X[right_mask], y[right_mask], depth + 1
        )

        self.nodes[node_id]["left"] = left_id
        self.nodes[node_id]["right"] = right_id

        return node_id

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("Expected X as 2D and y as 1D.")

        if len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must have equal non-zero lengths.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains non-finite values.")

        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.nodes = []

        self._build(X, y, depth=0)
        return self

    def _predict_one(self, x):
        node_id = 0

        while True:
            node = self.nodes[node_id]

            if node["feature"] == -1:
                return self.classes_[np.argmax(node["class_counts"])]

            feature = node["feature"]

            if x[feature] <= node["threshold"]:
                node_id = node["left"]
            else:
                node_id = node["right"]

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has an incompatible shape.")

        return np.asarray([
            self._predict_one(row) for row in X
        ])
