from typing import List, Optional, Tuple

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.models.base_model import BaseModel


class NeuralNetworkModel(BaseModel):
    """Simple feedforward neural network regressor with a linear output layer.

    Uses scikit-learn's MLPRegressor, which applies nonlinear hidden layers and an
    identity (linear) output activation for regression tasks.
    """

    def __init__(
        self,
        input_names: Optional[List[str]] = None,
        hidden_layer_sizes: Tuple[int, ...] = (16,),
        activation: str = "relu",
        alpha: float = 1e-4,
        learning_rate_init: float = 1e-3,
        max_iter: int = 3000,
        random_state: int = 7,
    ):
        """
        Initialize the instance with the provided configuration.

        Args:
            input_names (Optional[List[str]]): Input value for input names.
            hidden_layer_sizes (Tuple[int, ...]): Input value for hidden layer sizes.
            activation (str): Input value for activation.
            alpha (float): Input value for alpha.
            learning_rate_init (float): Input value for learning rate init.
            max_iter (int): Input value for max iter.
            random_state (int): Input value for random state.
        """
        self.input_names = input_names
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.activation = activation
        self.alpha = float(alpha)
        self.learning_rate_init = float(learning_rate_init)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

        self.pipeline_: Optional[Pipeline] = None
        self.training_inputs_: Optional[np.ndarray] = None
        self.training_residual_std_: Optional[np.ndarray] = None
        self.n_inputs_: Optional[int] = None
        self.n_outputs_: Optional[int] = None

    def _make_pipeline(self) -> Pipeline:
        """
        Internal helper to make pipeline.

        Returns:
            Pipeline: Return value produced by make pipeline.
        """
        return Pipeline(
            steps=[
                ("x_scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=self.hidden_layer_sizes,
                        activation=self.activation,
                        solver="adam",
                        alpha=self.alpha,
                        learning_rate_init=self.learning_rate_init,
                        max_iter=self.max_iter,
                        random_state=self.random_state,
                        early_stopping=False,
                    ),
                ),
            ]
        )

    def fit(self, X: np.ndarray, Y: np.ndarray, input_names: Optional[List[str]] = None) -> None:
        """
        Fit the requested result.

        Args:
            X (np.ndarray): Input value for x.
            Y (np.ndarray): Input value for y.
            input_names (Optional[List[str]]): Input value for input names.

        Returns:
            None: Return value produced by fit.
        """
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)

        n_samples, n_inputs = X.shape
        _, n_outputs = Y.shape
        if self.input_names is None:
            if input_names is None:
                raise ValueError("input_names must be provided when fitting the neural network model.")
            if len(input_names) != n_inputs:
                raise ValueError(
                    f"len(input_names)={len(input_names)} does not match n_inputs={n_inputs}"
                )
            self.input_names = list(input_names)

        self.pipeline_ = self._make_pipeline()
        self.pipeline_.fit(X, Y)
        Y_hat = np.asarray(self.pipeline_.predict(X), dtype=float)
        if Y_hat.ndim == 1:
            Y_hat = Y_hat.reshape(-1, 1)

        residuals = Y - Y_hat
        residual_std = np.std(residuals, axis=0, ddof=1) if n_samples > 1 else np.zeros(n_outputs)
        residual_std = np.maximum(residual_std, 1e-6)

        self.training_inputs_ = X.copy()
        self.training_residual_std_ = residual_std
        self.n_inputs_ = n_inputs
        self.n_outputs_ = n_outputs

    def _heuristic_std(self, X: np.ndarray) -> np.ndarray:
        """
        Internal helper to heuristic std.

        Args:
            X (np.ndarray): Input value for x.

        Returns:
            np.ndarray: Return value produced by heuristic std.
        """
        if self.training_inputs_ is None or self.training_residual_std_ is None:
            return np.zeros((X.shape[0], 1), dtype=float)
        mins = np.min(self.training_inputs_, axis=0)
        maxs = np.max(self.training_inputs_, axis=0)
        spans = np.maximum(maxs - mins, 1e-12)
        Xn = (X - mins) / spans
        Tn = (self.training_inputs_ - mins) / spans
        dists = np.linalg.norm(Xn[:, None, :] - Tn[None, :, :], axis=2)
        nearest = np.min(dists, axis=1, keepdims=True)
        distance_factor = 0.75 + nearest / (1.0 + nearest)
        return distance_factor * self.training_residual_std_.reshape(1, -1)

    def predict(self, X: np.ndarray, return_std: bool = False):
        """
        Predict and return the requested result.

        Args:
            X (np.ndarray): Input value for x.
            return_std (bool): Input value for return std.

        Returns:
            Any: Return value produced by predict.
        """
        if self.pipeline_ is None:
            raise ValueError("Model must be fit before calling predict().")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        mean = np.asarray(self.pipeline_.predict(X), dtype=float)
        if mean.ndim == 1:
            mean = mean.reshape(-1, 1)
        if not return_std:
            return mean
        std = self._heuristic_std(X)
        return mean, std

    def summary(self) -> str:
        """
        Return summary.

        Returns:
            str: Return value produced by summary.
        """
        if self.pipeline_ is None:
            return "NeuralNetworkModel(not fit)"
        return (
            f"NeuralNetworkModel(hidden_layers={self.hidden_layer_sizes}, activation={self.activation}, "
            f"n_inputs={self.n_inputs_}, n_outputs={self.n_outputs_})"
        )
