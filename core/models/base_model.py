from abc import ABC, abstractmethod
import numpy as np


class BaseModel(ABC):
    """Abstract base class for predictive models used by the AE pipeline."""

    @abstractmethod
    def fit(self, X: np.ndarray, Y: np.ndarray, **kwargs) -> None:
        """
        Fit the requested result.

        Args:
            X (np.ndarray): Input value for x.
            Y (np.ndarray): Input value for y.
            **kwargs (Any): Input value for **kwargs.

        Returns:
            None: Return value produced by fit.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray, return_std: bool = False):
        """
        Predict and return the requested result.

        Args:
            X (np.ndarray): Input value for x.
            return_std (bool): Input value for return std.

        Returns:
            Any: Return value produced by predict.
        """
        raise NotImplementedError

    @abstractmethod
    def summary(self) -> str:
        """
        Return summary.

        Returns:
            str: Return value produced by summary.
        """
        raise NotImplementedError
