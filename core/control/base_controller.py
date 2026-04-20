from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict


@dataclass
class Recommendation:
    """Container for the controller recommendation and its scoring terms."""

    inputs: Dict[str, float]
    predicted_outputs: Dict[str, float]

    total_cost: float
    quality_cost: float
    movement_cost: float
    uncertainty_cost: float

    confidence: float
    nearest_distance: float


class BaseController(ABC):
    """Abstract interface implemented by all experiment recommendation controllers."""

    @abstractmethod
    def recommend_next(self) -> Recommendation:
        """Build and return the next recommended experiment.

        Returns:
            Recommendation: Fully populated recommendation object for the next experiment.
        """
        raise NotImplementedError
