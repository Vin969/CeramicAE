from itertools import combinations_with_replacement
from typing import Optional, List

import numpy as np

from core.models.base_model import BaseModel


class PolynomialModel(BaseModel):
    """Generic polynomial ridge-regression model for static input-output mapping."""

    def __init__(self, degree: int = 2, lam: float = 1e-3):
        """
        Initialize the instance with the provided configuration.

        Args:
            degree (int): Input value for degree.
            lam (float): Input value for lam.
        """
        self.degree = degree
        self.lam = lam
        self.coef_: Optional[np.ndarray] = None
        self.feature_names_: Optional[List[str]] = None
        self.input_names_: Optional[List[str]] = None
        self.n_inputs_: Optional[int] = None
        self.n_outputs_: Optional[int] = None
        self.training_inputs_: Optional[np.ndarray] = None

    def _build_features(self, X: np.ndarray, input_names: Optional[List[str]] = None) -> np.ndarray:
        """
        Internal helper to build features.

        Args:
            X (np.ndarray): Input value for x.
            input_names (Optional[List[str]]): Input value for input names.

        Returns:
            np.ndarray: Return value produced by build features.
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")

        n_samples, n_inputs = X.shape
        if self.input_names_ is None:
            if input_names is None:
                raise ValueError("input_names must be provided when fitting the model.")
            if len(input_names) != n_inputs:
                raise ValueError(
                    f"len(input_names)={len(input_names)} does not match n_inputs={n_inputs}"
                )
            self.input_names_ = list(input_names)
            self.n_inputs_ = n_inputs
        elif n_inputs != self.n_inputs_:
            raise ValueError(f"Expected {self.n_inputs_} inputs, got {n_inputs}")

        feats = []
        names = []
        for i, name in enumerate(self.input_names_):
            feats.append(X[:, i])
            names.append(name)

        if self.degree >= 2:
            for i, j in combinations_with_replacement(range(n_inputs), 2):
                term = X[:, i] * X[:, j]
                term_name = f"{self.input_names_[i]}^2" if i == j else f"{self.input_names_[i]}*{self.input_names_[j]}"
                feats.append(term)
                names.append(term_name)

        feats.append(np.ones(n_samples))
        names.append("bias")
        self.feature_names_ = names
        return np.vstack(feats).T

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
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)

        Phi = self._build_features(X, input_names=input_names)
        n_features = Phi.shape[1]
        G = Phi.T @ Phi + self.lam * np.eye(n_features)
        rhs = Phi.T @ Y
        try:
            self.coef_ = np.linalg.solve(G, rhs)
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.pinv(G) @ rhs

        self.n_outputs_ = Y.shape[1]
        self.training_inputs_ = X.copy()

    def _heuristic_std(self, X: np.ndarray) -> np.ndarray:
        """
        Internal helper to heuristic std.

        Args:
            X (np.ndarray): Input value for x.

        Returns:
            np.ndarray: Return value produced by heuristic std.
        """
        if self.training_inputs_ is None or self.n_outputs_ is None:
            return np.zeros((X.shape[0], 1), dtype=float)
        mins = np.min(self.training_inputs_, axis=0)
        maxs = np.max(self.training_inputs_, axis=0)
        spans = np.maximum(maxs - mins, 1e-12)
        Xn = (X - mins) / spans
        Tn = (self.training_inputs_ - mins) / spans
        dists = np.linalg.norm(Xn[:, None, :] - Tn[None, :, :], axis=2)
        nearest = np.min(dists, axis=1, keepdims=True)
        std_scalar = nearest / (1.0 + nearest)
        return np.repeat(std_scalar, self.n_outputs_, axis=1)

    def predict(self, X: np.ndarray, return_std: bool = False):
        """
        Predict and return the requested result.

        Args:
            X (np.ndarray): Input value for x.
            return_std (bool): Input value for return std.

        Returns:
            Any: Return value produced by predict.
        """
        if self.coef_ is None:
            raise ValueError("Model must be fit before calling predict().")
        X = np.asarray(X, dtype=float)
        Phi = self._build_features(X)
        mean = Phi @ self.coef_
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
        if self.coef_ is None:
            return "PolynomialModel(not fit)"
        return (
            f"PolynomialModel(degree={self.degree}, n_inputs={self.n_inputs_}, "
            f"n_features={len(self.feature_names_)}, n_outputs={self.n_outputs_})"
        )
