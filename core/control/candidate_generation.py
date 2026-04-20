from __future__ import annotations

from math import prod
from typing import Dict, List, Tuple

import numpy as np


def _latin_hypercube(n_samples: int, n_dims: int, rng: np.random.Generator) -> np.ndarray:
    """
    Internal helper to latin hypercube.

    Args:
        n_samples (int): Input value for n samples.
        n_dims (int): Input value for n dims.
        rng (np.random.Generator): Input value for rng.

    Returns:
        np.ndarray: Return value produced by latin hypercube.
    """
    if n_samples <= 0:
        return np.zeros((0, n_dims), dtype=float)
    result = np.zeros((n_samples, n_dims), dtype=float)
    for j in range(n_dims):
        cut = np.linspace(0.0, 1.0, n_samples + 1)
        u = rng.uniform(low=cut[:-1], high=cut[1:])
        rng.shuffle(u)
        result[:, j] = u
    return result


def quantize_value(value: float, step: float | None, decimals: int | None, lo: float | None = None, hi: float | None = None) -> float:
    """
    Return quantize value.

    Args:
        value (float): Input value for value.
        step (float | None): Input value for step.
        decimals (int | None): Input value for decimals.
        lo (float | None): Input value for lo.
        hi (float | None): Input value for hi.

    Returns:
        float: Return value produced by quantize value.
    """
    out = float(value)
    if step is not None and step > 0:
        anchor = float(lo) if lo is not None else 0.0
        out = anchor + round((out - anchor) / step) * step
    if lo is not None:
        out = max(float(lo), out)
    if hi is not None:
        out = min(float(hi), out)
    if decimals is not None:
        out = round(out, int(decimals))
    return float(out)


def quantize_candidates(
    X: np.ndarray,
    input_names: List[str],
    input_bounds: Dict[str, Tuple[float, float]],
    input_steps: Dict[str, float] | None = None,
    input_decimals: Dict[str, int] | None = None,
) -> np.ndarray:
    """
    Return quantize candidates.

    Args:
        X (np.ndarray): Input value for x.
        input_names (List[str]): Input value for input names.
        input_bounds (Dict[str, Tuple[float, float]]): Input value for input bounds.
        input_steps (Dict[str, float] | None): Input value for input steps.
        input_decimals (Dict[str, int] | None): Input value for input decimals.

    Returns:
        np.ndarray: Return value produced by quantize candidates.
    """
    if X.size == 0:
        return X
    Xq = np.asarray(X, dtype=float).copy()
    input_steps = input_steps or {}
    input_decimals = input_decimals or {}
    for j, name in enumerate(input_names):
        lo, hi = input_bounds[name]
        step = input_steps.get(name)
        decimals = input_decimals.get(name)
        for i in range(Xq.shape[0]):
            Xq[i, j] = quantize_value(Xq[i, j], step=step, decimals=decimals, lo=lo, hi=hi)
    if Xq.shape[0] > 1:
        Xq = np.unique(Xq, axis=0)
    return Xq


def infer_search_space(
    input_names: List[str],
    input_bounds: Dict[str, Tuple[float, float]],
    observed_inputs: np.ndarray,
    input_roles: Dict[str, str] | None = None,
) -> tuple[List[str], Dict[str, Tuple[float, float]], Dict[str, float]]:
    """
    Infer and return search space.

    Args:
        input_names (List[str]): Input value for input names.
        input_bounds (Dict[str, Tuple[float, float]]): Input value for input bounds.
        observed_inputs (np.ndarray): Input value for observed inputs.
        input_roles (Dict[str, str] | None): Input value for input roles.

    Returns:
        tuple[List[str], Dict[str, Tuple[float, float]], Dict[str, float]]: Return value produced by infer search space.
    """
    X = np.asarray(observed_inputs, dtype=float)
    roles = input_roles or {}
    active_names: List[str] = []
    active_bounds: Dict[str, Tuple[float, float]] = {}
    frozen_values: Dict[str, float] = {}
    for j, name in enumerate(input_names):
        role = roles.get(name, 'active')
        col = X[:, j]
        latest = float(col[-1])
        if role != 'active':
            frozen_values[name] = latest
            continue
        lo_cfg, hi_cfg = input_bounds[name]
        uniq = np.unique(np.round(col, 6))
        if uniq.size <= 1:
            frozen_values[name] = latest
            continue
        lo_obs = float(np.min(col))
        hi_obs = float(np.max(col))
        lo = max(lo_cfg, lo_obs)
        hi = min(hi_cfg, hi_obs)
        if hi <= lo:
            frozen_values[name] = latest
            continue
        active_names.append(name)
        active_bounds[name] = (lo, hi)
    return active_names, active_bounds, frozen_values


def expand_candidates(
    active_candidates: np.ndarray,
    input_names: List[str],
    active_names: List[str],
    frozen_values: Dict[str, float],
) -> np.ndarray:
    """
    Return expand candidates.

    Args:
        active_candidates (np.ndarray): Input value for active candidates.
        input_names (List[str]): Input value for input names.
        active_names (List[str]): Input value for active names.
        frozen_values (Dict[str, float]): Input value for frozen values.

    Returns:
        np.ndarray: Return value produced by expand candidates.
    """
    if active_candidates.ndim == 1:
        active_candidates = active_candidates.reshape(1, -1)
    name_to_active_idx = {name: i for i, name in enumerate(active_names)}
    full = np.zeros((active_candidates.shape[0], len(input_names)), dtype=float)
    for j, name in enumerate(input_names):
        if name in frozen_values:
            full[:, j] = float(frozen_values[name])
        else:
            full[:, j] = active_candidates[:, name_to_active_idx[name]]
    return full


def build_candidate_points(
    input_names: List[str],
    input_bounds: Dict[str, Tuple[float, float]],
    n_grid: int,
    max_candidates: int,
    random_seed: int,
    include_boundaries: bool = True,
) -> np.ndarray:
    """
    Build and return candidate points.

    Args:
        input_names (List[str]): Input value for input names.
        input_bounds (Dict[str, Tuple[float, float]]): Input value for input bounds.
        n_grid (int): Input value for n grid.
        max_candidates (int): Input value for max candidates.
        random_seed (int): Input value for random seed.
        include_boundaries (bool): Input value for include boundaries.

    Returns:
        np.ndarray: Return value produced by build candidate points.
    """
    dims = len(input_names)
    if dims == 0:
        return np.zeros((1, 0), dtype=float)
    full_grid_size = int(prod([max(1, int(n_grid)) for _ in range(dims)]))
    if full_grid_size <= max_candidates:
        axes = []
        for name in input_names:
            lo, hi = input_bounds[name]
            axes.append(np.linspace(lo, hi, int(n_grid)))
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)

    rng = np.random.default_rng(int(random_seed))
    n_random = max(max_candidates, dims * 32)
    unit = _latin_hypercube(n_random, dims, rng)
    X = np.zeros((n_random, dims), dtype=float)
    for j, name in enumerate(input_names):
        lo, hi = input_bounds[name]
        X[:, j] = lo + unit[:, j] * (hi - lo)

    if include_boundaries:
        boundary_points = []
        mid = []
        for name in input_names:
            lo, hi = input_bounds[name]
            mid.append(0.5 * (lo + hi))
        boundary_points.append(mid)
        for j, name in enumerate(input_names):
            lo, hi = input_bounds[name]
            low_pt = list(mid)
            high_pt = list(mid)
            low_pt[j] = lo
            high_pt[j] = hi
            boundary_points.extend([low_pt, high_pt])
        X = np.vstack([X, np.asarray(boundary_points, dtype=float)])

    return X
