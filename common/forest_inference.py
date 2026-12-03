
import numpy as np
import tensorflow as tf


BATCH_SIZE = 2500
MAX_FEATURES = 10
MAX_CLASSES = 2


class ForestEngine:
    def __init__(self, engine_path):
        self.interpreter = tf.lite.Interpreter(
            model_path=str(engine_path)
        )
        self.interpreter.allocate_tensors()

        self.inputs = self.interpreter.get_input_details()
        self.outputs = self.interpreter.get_output_details()

        self.input_map = {
            item["name"].split(":")[0].split("/")[-1]: item
            for item in self.inputs
        }

        # Identify the classification probability output.
        self.probability_output = None

        for item in self.outputs:
            if tuple(item["shape"]) == (BATCH_SIZE, MAX_CLASSES):
                self.probability_output = item
                break

        if self.probability_output is None:
            raise RuntimeError(
                "Could not find classification output "
                f"with shape ({BATCH_SIZE}, {MAX_CLASSES})."
            )

        self.required_inputs = [
            "x",
            "feature",
            "threshold",
            "left",
            "right",
            "depth",
            "effective_alpha",
            "class_distribution",
            "node_count",
            "depth_limit",
            "alpha_limit",
        ]

        missing = [
            name for name in self.required_inputs
            if name not in self.input_map
        ]

        if missing:
            raise ValueError(
                f"Missing engine inputs: {missing}"
            )

    def _set_inputs(self, values):
        for name, tensor in self.input_map.items():
            if name not in values:
                continue

            value = np.asarray(
                values[name],
                dtype=tensor["dtype"]
            )

            expected_shape = tuple(tensor["shape"])

            if value.shape != expected_shape:
                raise ValueError(
                    f"{name}: expected {expected_shape}, "
                    f"got {value.shape}"
                )

            self.interpreter.set_tensor(
                tensor["index"],
                value
            )

    def predict_proba(
        self,
        X,
        arrays,
        metadata,
        depth_limit=12,
        alpha_limit=-1.0
    ):
        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        n_samples, n_features = X.shape

        if n_samples == 0:
            raise ValueError("X must contain at least one sample.")

        if n_features > MAX_FEATURES:
            raise ValueError(
                f"Engine supports at most {MAX_FEATURES} features."
            )

        n_trees = int(metadata["n_trees"])

        if n_trees <= 0:
            raise ValueError("Forest must contain at least one tree.")

        if arrays["feature"].shape[0] < n_trees:
            raise ValueError("Forest pack contains fewer trees than metadata.")

        # Pad features to the E2 engine's expected width.
        X_padded = np.zeros(
            (n_samples, MAX_FEATURES),
            dtype=np.float32
        )
        X_padded[:, :n_features] = X

        all_probabilities = []

        # Process samples in batches of 2500.
        for start in range(0, n_samples, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n_samples)

            current = X_padded[start:end]
            actual_size = len(current)

            X_batch = np.zeros(
                (BATCH_SIZE, MAX_FEATURES),
                dtype=np.float32
            )
            X_batch[:actual_size] = current

            probability_sum = np.zeros(
                (actual_size, MAX_CLASSES),
                dtype=np.float64
            )

            for tree_index in range(n_trees):
                values = {
                    "x": X_batch,
                    "feature": arrays["feature"][tree_index],
                    "threshold": arrays["threshold"][tree_index],
                    "left": arrays["left"][tree_index],
                    "right": arrays["right"][tree_index],
                    "depth": arrays["depth"][tree_index],
                    "effective_alpha": arrays["effective_alpha"][tree_index],
                    "class_distribution": arrays[
                        "class_distribution"
                    ][tree_index],
                    "node_count": np.array(
                        arrays["tree_node_count"][tree_index],
                        dtype=np.float32
                    ),
                    "depth_limit": np.array(
                        depth_limit,
                        dtype=np.float32
                    ),
                    "alpha_limit": np.array(
                        alpha_limit,
                        dtype=np.float32
                    ),
                }

                self._set_inputs(values)
                self.interpreter.invoke()

                # Retrieve the classification output.
                output = self.interpreter.get_tensor(
                    self.probability_output["index"]
                )

                if output.shape != (BATCH_SIZE, MAX_CLASSES):
                    raise RuntimeError(
                        f"Unexpected probability output shape: "
                        f"{output.shape}"
                    )

                # IMPORTANT: discard padded samples.
                output = output[:actual_size]

                # Normalize each tree's class distribution.
                output = output.astype(np.float64)

                row_sums = output.sum(
                    axis=1,
                    keepdims=True
                )

                if np.any(row_sums <= 0):
                    raise ValueError(
                        f"Tree {tree_index} returned an invalid "
                        "class distribution."
                    )

                output = output / row_sums

                probability_sum += output

            # Average probabilities across all trees.
            all_probabilities.append(
                probability_sum / n_trees
            )

        return np.concatenate(all_probabilities, axis=0)

    def predict(
        self,
        X,
        arrays,
        metadata,
        depth_limit=12,
        alpha_limit=-1.0
    ):
        probabilities = self.predict_proba(
            X,
            arrays,
            metadata,
            depth_limit,
            alpha_limit
        )

        classes = np.asarray(metadata["classes"])

        return classes[np.argmax(probabilities, axis=1)]
