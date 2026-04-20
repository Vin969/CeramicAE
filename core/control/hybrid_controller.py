from math import erf, sqrt
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.control.base_controller import BaseController, Recommendation
from core.control.candidate_generation import (
    build_candidate_points,
    expand_candidates,
    infer_search_space,
    quantize_candidates,
    quantize_value,
)
from core.models.base_model import BaseModel


class HybridController(BaseController):
    """Hybrid controller combining MPC-style tracking with Bayesian exploration.

    Objective combines:
      - target tracking in output space
      - smooth move penalty in input space
      - model uncertainty penalty
      - expected-improvement exploration bonus
    """

    def __init__(
        self,
        model: BaseModel,
        input_names: List[str],
        output_names: List[str],
        input_bounds: Dict[str, Tuple[float, float]],
        target_outputs: Dict[str, float],
        observed_inputs: np.ndarray,
        observed_outputs: np.ndarray,
        previous_input: Optional[np.ndarray] = None,
        n_grid: int = 5,
        max_candidates: int = 2000,
        random_seed: int = 7,
        quality_weights: Optional[Dict[str, float]] = None,
        output_scales: Optional[Dict[str, float]] = None,
        movement_weight: float = 0.01,
        uncertainty_weight: float = 0.2,
        exploration_weight: float = 0.2,
        input_steps: Optional[Dict[str, float]] = None,
        input_decimals: Optional[Dict[str, int]] = None,
        input_roles: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize the instance with the provided configuration.

        Args:
            model (BaseModel): Input value for model.
            input_names (List[str]): Input value for input names.
            output_names (List[str]): Input value for output names.
            input_bounds (Dict[str, Tuple[float, float]]): Input value for input bounds.
            target_outputs (Dict[str, float]): Input value for target outputs.
            observed_inputs (np.ndarray): Input value for observed inputs.
            observed_outputs (np.ndarray): Input value for observed outputs.
            previous_input (Optional[np.ndarray]): Input value for previous input.
            n_grid (int): Input value for n grid.
            max_candidates (int): Input value for max candidates.
            random_seed (int): Input value for random seed.
            quality_weights (Optional[Dict[str, float]]): Input value for quality weights.
            output_scales (Optional[Dict[str, float]]): Input value for output scales.
            movement_weight (float): Input value for movement weight.
            uncertainty_weight (float): Input value for uncertainty weight.
            exploration_weight (float): Input value for exploration weight.
            input_steps (Optional[Dict[str, float]]): Input value for input steps.
            input_decimals (Optional[Dict[str, int]]): Input value for input decimals.
            input_roles (Optional[Dict[str, str]]): Input value for input roles.
        """
        self.model = model
        self.input_names = list(input_names)
        self.output_names = list(output_names)
        self.input_bounds = input_bounds
        self.target_outputs = target_outputs
        self.observed_inputs = np.asarray(observed_inputs, dtype=float)
        self.observed_outputs = np.asarray(observed_outputs, dtype=float)
        self.previous_input = None if previous_input is None else np.asarray(previous_input, dtype=float)
        self.n_grid = int(n_grid)
        self.max_candidates = int(max_candidates)
        self.random_seed = int(random_seed)
        self.quality_weights = quality_weights or {name: 1.0 for name in self.output_names}
        self.output_scales = output_scales or {name: 1.0 for name in self.output_names}
        self.movement_weight = float(movement_weight)
        self.uncertainty_weight = float(uncertainty_weight)
        self.exploration_weight = float(exploration_weight)
        self.input_steps = input_steps or {}
        self.input_decimals = input_decimals or {}
        self.input_roles = input_roles or {}

        if self.observed_inputs.ndim != 2:
            raise ValueError(f"observed_inputs must be 2D, got shape {self.observed_inputs.shape}")
        if self.observed_inputs.shape[1] != len(self.input_names):
            raise ValueError(
                f"observed_inputs has {self.observed_inputs.shape[1]} columns, but len(input_names)={len(self.input_names)}"
            )
        if self.observed_outputs.ndim == 1:
            self.observed_outputs = self.observed_outputs.reshape(-1, 1)

        self.best_observed_quality_ = float(
            np.min([self._quality_cost(y) for y in self.observed_outputs])
        )

    def _build_candidate_grid(self) -> np.ndarray:
        """
        Internal helper to build candidate grid.

        Returns:
            np.ndarray: Return value produced by build candidate grid.
        """
        active_names, active_bounds, frozen_values = infer_search_space(
            input_names=self.input_names,
            input_bounds=self.input_bounds,
            observed_inputs=self.observed_inputs,
            input_roles=self.input_roles,
        )
        if not active_names:
            return self.observed_inputs[[-1]].copy()
        active_candidates = build_candidate_points(
            input_names=active_names,
            input_bounds=active_bounds,
            n_grid=self.n_grid,
            max_candidates=self.max_candidates,
            random_seed=self.random_seed,
        )
        active_candidates = quantize_candidates(
            active_candidates,
            input_names=active_names,
            input_bounds=active_bounds,
            input_steps=self.input_steps,
            input_decimals=self.input_decimals,
        )
        full_candidates = expand_candidates(
            active_candidates=active_candidates,
            input_names=self.input_names,
            active_names=active_names,
            frozen_values=frozen_values,
        )
        return quantize_candidates(
            full_candidates,
            input_names=self.input_names,
            input_bounds=self.input_bounds,
            input_steps=self.input_steps,
            input_decimals=self.input_decimals,
        )

    def _quality_cost(self, y_pred: np.ndarray) -> float:
        """
        Internal helper to quality cost.

        Args:
            y_pred (np.ndarray): Input value for y pred.

        Returns:
            float: Return value produced by quality cost.
        """
        cost = 0.0
        for i, name in enumerate(self.output_names):
            target = self.target_outputs[name]
            scale = self.output_scales[name]
            weight = self.quality_weights[name]
            err = (float(y_pred[i]) - target) / scale
            cost += weight * (err ** 2)
        return float(cost)

    def _movement_cost(self, u: np.ndarray) -> float:
        """
        Internal helper to movement cost.

        Args:
            u (np.ndarray): Input value for u.

        Returns:
            float: Return value produced by movement cost.
        """
        if self.previous_input is None:
            return 0.0
        norm_diff = []
        for i, name in enumerate(self.input_names):
            lo, hi = self.input_bounds[name]
            span = max(hi - lo, 1e-12)
            norm_diff.append((u[i] - self.previous_input[i]) / span)
        norm_diff = np.asarray(norm_diff, dtype=float)
        return float(self.movement_weight * np.sum(norm_diff ** 2))

    def _nearest_distance(self, u: np.ndarray) -> float:
        """
        Internal helper to nearest distance.

        Args:
            u (np.ndarray): Input value for u.

        Returns:
            float: Return value produced by nearest distance.
        """
        normalized_observed = []
        normalized_u = []
        for i, name in enumerate(self.input_names):
            lo, hi = self.input_bounds[name]
            span = max(hi - lo, 1e-12)
            normalized_observed.append((self.observed_inputs[:, i] - lo) / span)
            normalized_u.append((u[i] - lo) / span)
        normalized_observed = np.stack(normalized_observed, axis=1)
        normalized_u = np.asarray(normalized_u, dtype=float).reshape(1, -1)
        dists = np.linalg.norm(normalized_observed - normalized_u, axis=1)
        return float(np.min(dists))

    def _confidence(self, u: np.ndarray):
        """
        Internal helper to confidence.

        Args:
            u (np.ndarray): Input value for u.

        Returns:
            Any: Return value produced by confidence.
        """
        nearest_dist = self._nearest_distance(u)
        confidence = 1.0 / (1.0 + nearest_dist)
        return float(confidence), float(nearest_dist)

    @staticmethod
    def _norm_pdf(z: np.ndarray) -> np.ndarray:
        """
        Internal helper to norm pdf.

        Args:
            z (np.ndarray): Input value for z.

        Returns:
            np.ndarray: Return value produced by norm pdf.
        """
        return np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)

    @staticmethod
    def _norm_cdf(z: np.ndarray) -> np.ndarray:
        """
        Internal helper to norm cdf.

        Args:
            z (np.ndarray): Input value for z.

        Returns:
            np.ndarray: Return value produced by norm cdf.
        """
        return 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))

    def _aggregate_std(self, std_vec: np.ndarray) -> float:
        """
        Internal helper to aggregate std.

        Args:
            std_vec (np.ndarray): Input value for std vec.

        Returns:
            float: Return value produced by aggregate std.
        """
        total = 0.0
        for i, name in enumerate(self.output_names):
            weight = self.quality_weights[name]
            scale = self.output_scales[name]
            total += weight * (float(std_vec[i]) / scale) ** 2
        return float(np.sqrt(total))

    def _expected_improvement(self, mean_quality: float, std_quality: float) -> float:
        """
        Internal helper to expected improvement.

        Args:
            mean_quality (float): Input value for mean quality.
            std_quality (float): Input value for std quality.

        Returns:
            float: Return value produced by expected improvement.
        """
        if std_quality <= 1e-12:
            return max(self.best_observed_quality_ - mean_quality, 0.0)
        improvement = self.best_observed_quality_ - mean_quality
        z = improvement / std_quality
        return float(improvement * self._norm_cdf(z) + std_quality * self._norm_pdf(z))

    def recommend_next(self) -> Recommendation:
        """
        Recommend and return next.

        Returns:
            Recommendation: Return value produced by recommend next.
        """
        candidates = self._build_candidate_grid()
        mean, std = self.model.predict(candidates, return_std=True)
        best_idx = None
        best_total_cost = None
        best_breakdown = None
        for i in range(len(candidates)):
            u = candidates[i]
            y_mean = mean[i]
            y_std = std[i]
            quality_cost = self._quality_cost(y_mean)
            movement_cost = self._movement_cost(u)
            quality_std = self._aggregate_std(y_std)
            exploration_bonus = self.exploration_weight * self._expected_improvement(quality_cost, quality_std)
            uncertainty_cost = self.uncertainty_weight * quality_std
            total_cost = quality_cost + movement_cost + uncertainty_cost - exploration_bonus
            confidence, nearest_dist = self._confidence(u)
            if best_total_cost is None or total_cost < best_total_cost:
                best_idx = i
                best_total_cost = total_cost
                best_breakdown = {
                    'quality_cost': float(quality_cost),
                    'movement_cost': float(movement_cost),
                    'uncertainty_cost': float(uncertainty_cost - exploration_bonus),
                    'confidence': float(confidence),
                    'nearest_distance': float(nearest_dist),
                }

        best_u = candidates[best_idx].copy()
        for i, name in enumerate(self.input_names):
            lo, hi = self.input_bounds[name]
            best_u[i] = quantize_value(
                best_u[i],
                step=self.input_steps.get(name),
                decimals=self.input_decimals.get(name),
                lo=lo,
                hi=hi,
            )
        best_y = mean[best_idx]
        return Recommendation(
            inputs={name: float(best_u[i]) for i, name in enumerate(self.input_names)},
            predicted_outputs={name: float(best_y[i]) for i, name in enumerate(self.output_names)},
            total_cost=float(best_total_cost),
            quality_cost=best_breakdown['quality_cost'],
            movement_cost=best_breakdown['movement_cost'],
            uncertainty_cost=best_breakdown['uncertainty_cost'],
            confidence=best_breakdown['confidence'],
            nearest_distance=best_breakdown['nearest_distance'],
        )
