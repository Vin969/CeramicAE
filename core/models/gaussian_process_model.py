from typing import List, Optional

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from core.models.base_model import BaseModel


class GaussianProcessModel(BaseModel):
    """Multi-output Gaussian Process surrogate using one GP per output."""

    def __init__(
        self,
        input_names: Optional[List[str]] = None,
        noise_level: float = 1e-6,
        n_restarts_optimizer: int = 1,
        normalize_y: bool = True,
    ):
        """
        Initialize the instance with the provided configuration.

        Args:
            input_names (Optional[List[str]]): Input value for input names.
            noise_level (float): Input value for noise level.
            n_restarts_optimizer (int): Input value for n restarts optimizer.
            normalize_y (bool): Input value for normalize y.
        """
        self.input_names = input_names
        self.noise_level = float(noise_level)
        self.n_restarts_optimizer = int(n_restarts_optimizer)
        self.normalize_y = bool(normalize_y)
        self.models_: List[GaussianProcessRegressor] = []
        self.n_inputs_: Optional[int] = None
        self.n_outputs_: Optional[int] = None

    def _make_regressor(self) -> GaussianProcessRegressor:
        """
        Internal helper to make regressor.

        Returns:
            GaussianProcessRegressor: Return value produced by make regressor.
        """
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(length_scale=1.0, length_scale_bounds=(1e-3, 1e3))
            + WhiteKernel(noise_level=self.noise_level, noise_level_bounds=(1e-10, 1e1))
        )
        return GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=self.normalize_y,
            n_restarts_optimizer=self.n_restarts_optimizer,
            random_state=0,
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
                raise ValueError("input_names must be provided when fitting the GP model.")
            if len(input_names) != n_inputs:
                raise ValueError(
                    f"len(input_names)={len(input_names)} does not match n_inputs={n_inputs}"
                )
            self.input_names = list(input_names)
        self.n_inputs_ = n_inputs
        self.n_outputs_ = n_outputs
        self.models_ = []
        for j in range(n_outputs):
            gp = self._make_regressor()
            gp.fit(X, Y[:, j])
            self.models_.append(gp)

    def predict(self, X: np.ndarray, return_std: bool = False):
        """
        Predict and return the requested result.

        Args:
            X (np.ndarray): Input value for x.
            return_std (bool): Input value for return std.

        Returns:
            Any: Return value produced by predict.
        """
        if not self.models_:
            raise ValueError("Model must be fit before calling predict().")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        means = []
        stds = []
        for gp in self.models_:
            if return_std:
                mean_j, std_j = gp.predict(X, return_std=True)
                means.append(mean_j)
                stds.append(std_j)
            else:
                mean_j = gp.predict(X, return_std=False)
                means.append(mean_j)
        mean = np.column_stack(means)
        if not return_std:
            return mean
        std = np.column_stack(stds)
        return mean, std

    def summary(self) -> str:
        """
        Return summary.

        Returns:
            str: Return value produced by summary.
        """
        if not self.models_:
            return "GaussianProcessModel(not fit)"
        return f"GaussianProcessModel(n_inputs={self.n_inputs_}, n_outputs={self.n_outputs_}, n_models={len(self.models_)})"
