
from pathlib import Path

import numpy as np
import tensorflow as tf

from common.packs import read_pack


BATCH_SIZE = 2500
MAX_FEATURES = 10
MAX_NODES = 8191
MAX_CLASSES = 2


class BoostingEngine:
    def __init__(
        self,
        engine_path="out/models/engine_tree_b2500.tflite",
    ):
        self.engine_path = str(engine_path)

        if not Path(self.engine_path).exists():
            raise FileNotFoundError(
                f"Tree engine not found: {self.engine_path}"
            )

        self.interpreter = tf.lite.Interpreter(
            model_path=self.engine_path
        )
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        self.input_map = self._resolve_inputs()

        self.regression_output = None
        self.probability_output = None

        for detail in self.output_details:
            shape = tuple(detail["shape"])

            if shape == (BATCH_SIZE,):
                self.regression_output = detail

            elif shape == (BATCH_SIZE, MAX_CLASSES):
                self.probability_output = detail

        if self.regression_output is None:
            raise RuntimeError("Regression output not found in E2.")

        if self.probability_output is None:
            raise RuntimeError("Probability output not found in E2.")

    def _resolve_inputs(self):
        """Map E2 input tensor names to their expected names."""
        expected = {
            "x",
            "feature",
            "threshold",
            "left",
            "right",
            "class_distribution",
            "depth",
            "effective_alpha",
            "node_count",
            "depth_limit",
            "alpha_limit",
        }

        mapping = {}

        for detail in self.input_details:
            name = detail["name"].split(":")[0].split("/")[-1]

            if name.startswith("serving_default_"):
                name = name[len("serving_default_"):]

            if name in expected:
                mapping[name] = detail

        missing = expected - set(mapping)

        if missing:
            raise RuntimeError(
                f"Missing E2 input tensors: {sorted(missing)}"
            )

        return mapping

    def _set_input(self, name, value):
        detail = self.input_map[name]

        value = np.asarray(value, dtype=np.float32)

        expected_shape = tuple(detail["shape"])

        if value.shape != expected_shape:
            raise ValueError(
                f"Input {name}: expected {expected_shape}, "
                f"got {value.shape}"
            )

        self.interpreter.set_tensor(
            detail["index"],
            value,
        )

    def _prepare_features(self, X):
        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] > MAX_FEATURES:
            raise ValueError(
                f"E2 supports at most {MAX_FEATURES} features."
            )

        padded = np.zeros(
            (len(X), MAX_FEATURES),
            dtype=np.float32,
        )

        padded[:, :X.shape[1]] = X

        return padded

    def _invoke_tree(self, X_batch, arrays, round_index):
        """
        Run one compact tree through E2.

        The compact tree is padded to E2's 8191-node format.
        """
        node_count = int(
            arrays["tree_node_count"][round_index]
        )

        if node_count <= 0 or node_count > MAX_NODES:
            raise ValueError(
                f"Invalid node count: {node_count}"
            )

        feature = np.zeros(MAX_NODES, dtype=np.float32)
        threshold = np.zeros(MAX_NODES, dtype=np.float32)
        left = np.full(MAX_NODES, -1, dtype=np.float32)
        right = np.full(MAX_NODES, -1, dtype=np.float32)
        depth = np.zeros(MAX_NODES, dtype=np.float32)
        effective_alpha = np.zeros(MAX_NODES, dtype=np.float32)

        class_distribution = np.zeros(
            (MAX_NODES, MAX_CLASSES),
            dtype=np.float32,
        )

        feature[:node_count] = arrays["feature"][
            round_index, :node_count
        ]

        threshold[:node_count] = arrays["threshold"][
            round_index, :node_count
        ]

        left[:node_count] = arrays["left"][
            round_index, :node_count
        ]

        right[:node_count] = arrays["right"][
            round_index, :node_count
        ]

        depth[:node_count] = arrays["depth"][
            round_index, :node_count
        ]

        class_distribution[:node_count] = (
            arrays["class_distribution"][
                round_index, :node_count
            ]
        )

        # No pruning: use the complete trained tree.
        self._set_input("x", X_batch)
        self._set_input("feature", feature)
        self._set_input("threshold", threshold)
        self._set_input("left", left)
        self._set_input("right", right)
        self._set_input(
            "class_distribution",
            class_distribution,
        )
        self._set_input("depth", depth)
        self._set_input("effective_alpha", effective_alpha)

        self._set_input(
            "node_count",
            np.array(node_count, dtype=np.float32),
        )

        self._set_input(
            "depth_limit",
            np.array(12, dtype=np.float32),
        )

        self._set_input(
            "alpha_limit",
            np.array(-1, dtype=np.float32),
        )

        self.interpreter.invoke()

        regression_values = self.interpreter.get_tensor(
            self.regression_output["index"]
        )

        probabilities = self.interpreter.get_tensor(
            self.probability_output["index"]
        )

        return regression_values, probabilities

    def _load_pack(self, prefix):
        arrays, metadata = read_pack(str(prefix))

        algorithm = metadata.get("algorithm")

        if algorithm not in (
            "gradient_boosting",
            "adaboost",
        ):
            raise ValueError(
                f"Unsupported boosting algorithm: {algorithm}"
            )

        return arrays, metadata

    def _validate_rounds(self, arrays, metadata, rounds):
        total_rounds = int(metadata["n_rounds"])

        if rounds is None:
            rounds = total_rounds

        rounds = int(rounds)

        if rounds < 1 or rounds > total_rounds:
            raise ValueError(
                f"rounds must be between 1 and {total_rounds}"
            )

        return rounds

    def gradient_predict_raw(
        self,
        X,
        prefix,
        rounds=None,
    ):
        """
        Return Gradient Boosting raw decision scores.

        raw_score = initial_log_odds
                    + sum(learning_rate * tree_prediction)
        """
        arrays, metadata = self._load_pack(prefix)

        if metadata["algorithm"] != "gradient_boosting":
            raise ValueError(
                "Expected a Gradient Boosting pack."
            )

        rounds = self._validate_rounds(
            arrays, metadata, rounds
        )

        X = self._prepare_features(X)

        initial_log_odds = float(
            metadata["initial_log_odds"]
        )

        tree_weights = arrays["tree_weight"]

        results = []

        for start in range(0, len(X), BATCH_SIZE):
            X_batch = X[start:start + BATCH_SIZE]
            actual_size = len(X_batch)

            padded_X = np.zeros(
                (BATCH_SIZE, MAX_FEATURES),
                dtype=np.float32,
            )

            padded_X[:actual_size] = X_batch

            raw_scores = np.full(
                actual_size,
                initial_log_odds,
                dtype=np.float64,
            )

            for tree_index in range(rounds):
                regression_values, _ = self._invoke_tree(
                    padded_X,
                    arrays,
                    tree_index,
                )

                predictions = regression_values[:actual_size]

                raw_scores += (
                    float(tree_weights[tree_index])
                    * predictions.astype(np.float64)
                )

            results.append(raw_scores)

        return np.concatenate(results)

    def gradient_predict_proba(
        self,
        X,
        prefix,
        rounds=None,
    ):
        """Convert Gradient Boosting raw scores to probabilities."""
        raw_scores = self.gradient_predict_raw(
            X,
            prefix,
            rounds,
        )

        # Numerically stable sigmoid.
        probabilities_positive = np.empty_like(raw_scores)

        positive = raw_scores >= 0

        probabilities_positive[positive] = (
            1.0 / (1.0 + np.exp(-raw_scores[positive]))
        )

        exp_values = np.exp(raw_scores[~positive])

        probabilities_positive[~positive] = (
            exp_values / (1.0 + exp_values)
        )

        return np.column_stack(
            [
                1.0 - probabilities_positive,
                probabilities_positive,
            ]
        )

    def gradient_predict(
        self,
        X,
        prefix,
        rounds=None,
    ):
        """Return Gradient Boosting class predictions."""
        arrays, metadata = self._load_pack(prefix)

        probabilities = self.gradient_predict_proba(
            X,
            prefix,
            rounds,
        )

        classes = np.asarray(metadata["classes"])

        return classes[np.argmax(probabilities, axis=1)]

    def adaboost_decision_function(
        self,
        X,
        prefix,
        rounds=None,
    ):
        """
        Return the weighted AdaBoost class-vote difference.

        Positive score favors classes_[1].
        Negative score favors classes_[0].
        """
        arrays, metadata = self._load_pack(prefix)

        if metadata["algorithm"] != "adaboost":
            raise ValueError("Expected an AdaBoost pack.")

        rounds = self._validate_rounds(
            arrays, metadata, rounds
        )

        X = self._prepare_features(X)

        classes = np.asarray(metadata["classes"])

        tree_weights = arrays["tree_weight"]

        results = []

        for start in range(0, len(X), BATCH_SIZE):
            X_batch = X[start:start + BATCH_SIZE]
            actual_size = len(X_batch)

            padded_X = np.zeros(
                (BATCH_SIZE, MAX_FEATURES),
                dtype=np.float32,
            )

            padded_X[:actual_size] = X_batch

            scores = np.zeros(
                actual_size,
                dtype=np.float64,
            )

            for tree_index in range(rounds):
                _, probabilities = self._invoke_tree(
                    padded_X,
                    arrays,
                    tree_index,
                )

                probabilities = probabilities[:actual_size]

                predicted_indices = np.argmax(
                    probabilities,
                    axis=1,
                )

                predictions = np.where(
                    predicted_indices == 1,
                    1.0,
                    -1.0,
                )

                scores += (
                    float(tree_weights[tree_index])
                    * predictions
                )

            results.append(scores)

        return np.concatenate(results)

    def adaboost_predict(
        self,
        X,
        prefix,
        rounds=None,
    ):
        """Return weighted-vote AdaBoost class predictions."""
        arrays, metadata = self._load_pack(prefix)

        scores = self.adaboost_decision_function(
            X,
            prefix,
            rounds,
        )

        classes = np.asarray(metadata["classes"])

        return np.where(
            scores > 0,
            classes[1],
            classes[0],
        )
