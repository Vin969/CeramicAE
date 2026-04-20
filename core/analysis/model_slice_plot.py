from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from configs.experiment_config import ExperimentConfig
from core.control.candidate_generation import quantize_value
from core.domain.experiment_record import ExperimentRecord


def _build_input_matrix(records: List[ExperimentRecord], input_names: List[str]) -> np.ndarray:
    """
    Internal helper to build input matrix.

    Args:
        records (List[ExperimentRecord]): Input value for records.
        input_names (List[str]): Input value for input names.

    Returns:
        np.ndarray: Return value produced by build input matrix.
    """
    return np.array([[float(r.inputs[name]) for name in input_names] for r in records], dtype=float)


def _build_output_matrix(records: List[ExperimentRecord], output_names: List[str]) -> np.ndarray:
    """
    Internal helper to build output matrix.

    Args:
        records (List[ExperimentRecord]): Input value for records.
        output_names (List[str]): Input value for output names.

    Returns:
        np.ndarray: Return value produced by build output matrix.
    """
    return np.array([[float(r.outputs[name]) for name in output_names] for r in records], dtype=float)


def default_fixed_inputs(config: ExperimentConfig, records: List[ExperimentRecord]) -> Dict[str, float]:
    """
    Return default fixed inputs.

    Args:
        config (ExperimentConfig): Input value for config.
        records (List[ExperimentRecord]): Input value for records.

    Returns:
        Dict[str, float]: Return value produced by default fixed inputs.
    """
    if records:
        latest = records[-1]
        return {name: float(latest.inputs[name]) for name in config.input_names}
    fixed: Dict[str, float] = {}
    for name in config.input_names:
        low, high = config.input_bounds[name]
        fixed[name] = 0.5 * (low + high)
    return fixed


def supported_input_range(records: List[ExperimentRecord], config: ExperimentConfig, input_name: str) -> Optional[Tuple[float, float]]:
    """
    Return supported input range.

    Args:
        records (List[ExperimentRecord]): Input value for records.
        config (ExperimentConfig): Input value for config.
        input_name (str): Input value for input name.

    Returns:
        Optional[Tuple[float, float]]: Return value produced by supported input range.
    """
    if not records:
        return None
    X = _build_input_matrix(records, config.input_names)
    idx = config.input_names.index(input_name)
    vals = X[:, idx]
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    if abs(hi - lo) < 1e-12:
        return None
    return lo, hi


def _quantized_axis(low: float, high: float, step: Optional[float], decimals: Optional[int], n_points: int) -> np.ndarray:
    """
    Internal helper to quantized axis.

    Args:
        low (float): Input value for low.
        high (float): Input value for high.
        step (Optional[float]): Input value for step.
        decimals (Optional[int]): Input value for decimals.
        n_points (int): Input value for n points.

    Returns:
        np.ndarray: Return value produced by quantized axis.
    """
    base = np.linspace(low, high, n_points)
    q = [quantize_value(v, step=step, decimals=decimals, lo=low, hi=high) for v in base]
    arr = np.unique(np.asarray(q, dtype=float))
    if arr.size < 2:
        arr = np.array([low, high], dtype=float)
    return arr


def _slice_support_score(std_1d: np.ndarray) -> float:
    """
    Internal helper to slice support score.

    Args:
        std_1d (np.ndarray): Input value for std 1d.

    Returns:
        float: Return value produced by slice support score.
    """
    if std_1d.size == 0:
        return 0.0
    max_std = float(np.max(std_1d))
    mean_std = float(np.mean(std_1d))
    if max_std <= 1e-12:
        return 1.0
    relative = mean_std / max_std
    return float(max(0.0, min(1.0, 1.0 - relative)))


def compute_model_slice_data(
    model,
    config: ExperimentConfig,
    records: List[ExperimentRecord],
    varied_input: str,
    output_name: str,
    fixed_inputs: Optional[Dict[str, float]] = None,
    n_points: int = 120,
    uncertainty_scale: float = 2.0,
    overlay_tolerance_fraction: float = 0.10,
):
    """
    Compute and return model slice data.

    Args:
        model (Any): Input value for model.
        config (ExperimentConfig): Input value for config.
        records (List[ExperimentRecord]): Input value for records.
        varied_input (str): Input value for varied input.
        output_name (str): Input value for output name.
        fixed_inputs (Optional[Dict[str, float]]): Input value for fixed inputs.
        n_points (int): Input value for n points.
        uncertainty_scale (float): Input value for uncertainty scale.
        overlay_tolerance_fraction (float): Input value for overlay tolerance fraction.

    Returns:
        Any: Return value produced by compute model slice data.
    """
    if varied_input not in config.input_names:
        raise ValueError(f'Unknown input: {varied_input}')
    if output_name not in config.output_names:
        raise ValueError(f'Unknown output: {output_name}')
    if not records:
        raise ValueError('At least one record is required to build a model slice plot.')

    supported = supported_input_range(records, config, varied_input)
    if supported is None:
        raise ValueError(f'{varied_input} has no variation in the stored data yet.')

    if fixed_inputs is None:
        fixed_inputs = default_fixed_inputs(config, records)
    else:
        fixed_inputs = dict(fixed_inputs)

    output_idx = config.output_names.index(output_name)
    varied_idx = config.input_names.index(varied_input)

    x_low, x_high = supported
    x_grid = _quantized_axis(
        x_low,
        x_high,
        step=config.input_steps.get(varied_input),
        decimals=config.input_decimals.get(varied_input),
        n_points=n_points,
    )

    X_slice = []
    for x in x_grid:
        row = []
        for name in config.input_names:
            row.append(float(x) if name == varied_input else float(fixed_inputs[name]))
        X_slice.append(row)
    X_slice = np.asarray(X_slice, dtype=float)

    mean, std = model.predict(X_slice, return_std=True)
    mean_1d = mean[:, output_idx]
    std_1d = std[:, output_idx]
    lower = mean_1d - uncertainty_scale * std_1d
    upper = mean_1d + uncertainty_scale * std_1d

    X_obs = _build_input_matrix(records, config.input_names)
    Y_obs = _build_output_matrix(records, config.output_names)
    keep_mask = np.ones(len(records), dtype=bool)
    for j, name in enumerate(config.input_names):
        if name == varied_input:
            continue
        vals = X_obs[:, j]
        span = max(float(np.max(vals) - np.min(vals)), 1e-12)
        tol = overlay_tolerance_fraction * span
        if tol <= 1e-12:
            continue
        fixed_val = float(fixed_inputs[name])
        keep_mask &= np.abs(vals - fixed_val) <= tol

    X_near = X_obs[keep_mask]
    Y_near = Y_obs[keep_mask]
    x_all = X_obs[:, varied_idx]
    y_all = Y_obs[:, output_idx]
    x_near = X_near[:, varied_idx] if len(X_near) > 0 else np.array([], dtype=float)
    y_near = Y_near[:, output_idx] if len(Y_near) > 0 else np.array([], dtype=float)

    support_score = _slice_support_score(std_1d)
    uncertainty_flatness = float(np.std(std_1d) / (np.mean(std_1d) + 1e-12)) if np.mean(std_1d) > 1e-12 else 0.0

    return {
        'varied_input': varied_input,
        'output_name': output_name,
        'x_grid': x_grid,
        'mean': mean_1d,
        'std': std_1d,
        'lower': lower,
        'upper': upper,
        'x_all': x_all,
        'y_all': y_all,
        'x_near': x_near,
        'y_near': y_near,
        'fixed_inputs': fixed_inputs,
        'supported_range': supported,
        'support_score': support_score,
        'uncertainty_flatness': uncertainty_flatness,
    }


def _add_rug(ax, x_values: np.ndarray):
    """
    Internal helper to add rug.

    Args:
        ax (Any): Input value for ax.
        x_values (np.ndarray): Input value for x values.

    Returns:
        Any: Return value produced by add rug.
    """
    if x_values.size == 0:
        return
    ymin, ymax = ax.get_ylim()
    y_rug = ymin + 0.03 * (ymax - ymin if ymax > ymin else 1.0)
    ax.scatter(x_values, np.full_like(x_values, y_rug), marker='|', s=180, alpha=0.7, label='Sample support')


def build_model_slice_plot(
    model,
    config: ExperimentConfig,
    records: List[ExperimentRecord],
    varied_input: str,
    output_name: str,
    fixed_inputs: Optional[Dict[str, float]] = None,
    n_points: int = 120,
    uncertainty_scale: float = 2.0,
    overlay_tolerance_fraction: float = 0.10,
    input_labels: Optional[Dict[str, str]] = None,
    output_labels: Optional[Dict[str, str]] = None,
):
    """
    Build and return model slice plot.

    Args:
        model (Any): Input value for model.
        config (ExperimentConfig): Input value for config.
        records (List[ExperimentRecord]): Input value for records.
        varied_input (str): Input value for varied input.
        output_name (str): Input value for output name.
        fixed_inputs (Optional[Dict[str, float]]): Input value for fixed inputs.
        n_points (int): Input value for n points.
        uncertainty_scale (float): Input value for uncertainty scale.
        overlay_tolerance_fraction (float): Input value for overlay tolerance fraction.
        input_labels (Optional[Dict[str, str]]): Input value for input labels.
        output_labels (Optional[Dict[str, str]]): Input value for output labels.

    Returns:
        Any: Return value produced by build model slice plot.
    """
    slice_data = compute_model_slice_data(
        model=model,
        config=config,
        records=records,
        varied_input=varied_input,
        output_name=output_name,
        fixed_inputs=fixed_inputs,
        n_points=n_points,
        uncertainty_scale=uncertainty_scale,
        overlay_tolerance_fraction=overlay_tolerance_fraction,
    )

    input_labels = input_labels or {}
    output_labels = output_labels or {}
    x_label = input_labels.get(varied_input, varied_input)
    y_label = output_labels.get(output_name, output_name)
    fixed_inputs = slice_data['fixed_inputs']

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(slice_data['x_grid'], slice_data['mean'], linewidth=2.0, label='Predicted mean')
    show_band = bool(np.max(slice_data['std']) > 1e-8)
    if show_band:
        ax.fill_between(slice_data['x_grid'], slice_data['lower'], slice_data['upper'], alpha=0.22, label=f'Uncertainty band (±{uncertainty_scale:.0f}σ)')
    if slice_data['x_near'].size > 0:
        ax.scatter(slice_data['x_near'], slice_data['y_near'], label='Observed nearby samples', zorder=3)
    else:
        ax.scatter(slice_data['x_all'], slice_data['y_all'], alpha=0.45, label='Observed samples', zorder=3)
    _add_rug(ax, slice_data['x_all'])
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(f'Learned relationship: {y_label} vs {x_label}')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    fig.tight_layout()
    fixed_summary = ', '.join(
        f"{input_labels.get(name, name)}={fixed_inputs[name]:.{config.input_decimals.get(name, 3)}f}"
        for name in config.input_names if name != varied_input
    )
    return fig, fixed_summary, slice_data


def build_one_input_many_outputs_plot(
    model,
    config: ExperimentConfig,
    records: List[ExperimentRecord],
    varied_input: str,
    fixed_inputs: Dict[str, float],
    output_names: Optional[List[str]] = None,
    input_labels: Optional[Dict[str, str]] = None,
    output_labels: Optional[Dict[str, str]] = None,
):
    """
    Build and return one input many outputs plot.

    Args:
        model (Any): Input value for model.
        config (ExperimentConfig): Input value for config.
        records (List[ExperimentRecord]): Input value for records.
        varied_input (str): Input value for varied input.
        fixed_inputs (Dict[str, float]): Input value for fixed inputs.
        output_names (Optional[List[str]]): Input value for output names.
        input_labels (Optional[Dict[str, str]]): Input value for input labels.
        output_labels (Optional[Dict[str, str]]): Input value for output labels.

    Returns:
        Any: Return value produced by build one input many outputs plot.
    """
    outputs = output_names or list(config.output_names)
    input_labels = input_labels or {}
    output_labels = output_labels or {}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    slice_results = {}
    cmap = plt.get_cmap('tab10')
    for idx, output_name in enumerate(outputs):
        sd = compute_model_slice_data(model, config, records, varied_input, output_name, fixed_inputs=fixed_inputs)
        slice_results[output_name] = sd
        color = cmap(idx % 10)
        ax.plot(sd['x_grid'], sd['mean'], linewidth=2.0, color=color, label=output_labels.get(output_name, output_name))
        if np.max(sd['std']) > 1e-8:
            ax.fill_between(sd['x_grid'], np.clip(sd['lower'], 0.0, 1.0), np.clip(sd['upper'], 0.0, 1.0), alpha=0.08, color=color)
        ax.scatter(sd['x_all'], sd['y_all'], alpha=0.28, s=20, color=color, zorder=3)
    all_x = np.concatenate([slice_results[o]['x_all'] for o in outputs if slice_results[o]['x_all'].size > 0]) if outputs else np.array([])
    _add_rug(ax, all_x)
    ax.set_xlabel(input_labels.get(varied_input, varied_input))
    ax.set_ylabel('Output metric value')
    ax.set_ylim(0.0, 1.0)
    ax.set_title(f'One input to all outputs: {input_labels.get(varied_input, varied_input)}')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', ncol=2)
    fig.tight_layout()
    return fig, slice_results


def build_one_output_many_inputs_plot(
    model,
    config: ExperimentConfig,
    records: List[ExperimentRecord],
    output_name: str,
    fixed_inputs: Dict[str, float],
    input_names: Optional[List[str]] = None,
    input_labels: Optional[Dict[str, str]] = None,
    output_labels: Optional[Dict[str, str]] = None,
):
    """
    Build and return one output many inputs plot.

    Args:
        model (Any): Input value for model.
        config (ExperimentConfig): Input value for config.
        records (List[ExperimentRecord]): Input value for records.
        output_name (str): Input value for output name.
        fixed_inputs (Dict[str, float]): Input value for fixed inputs.
        input_names (Optional[List[str]]): Input value for input names.
        input_labels (Optional[Dict[str, str]]): Input value for input labels.
        output_labels (Optional[Dict[str, str]]): Input value for output labels.

    Returns:
        Any: Return value produced by build one output many inputs plot.
    """
    inputs = input_names or list(config.input_names)
    input_labels = input_labels or {}
    output_labels = output_labels or {}
    valid_inputs = []
    slice_results = {}
    for input_name in inputs:
        if supported_input_range(records, config, input_name) is None:
            continue
        valid_inputs.append(input_name)
    if not valid_inputs:
        raise ValueError('No inputs have enough variation to build this view yet.')
    n = len(valid_inputs)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, max(3.2 * nrows, 4.0)), squeeze=False)
    axes_flat = axes.ravel()
    for ax in axes_flat[n:]:
        ax.axis('off')
    for ax, input_name in zip(axes_flat, valid_inputs):
        sd = compute_model_slice_data(model, config, records, input_name, output_name, fixed_inputs=fixed_inputs)
        slice_results[input_name] = sd
        ax.plot(sd['x_grid'], sd['mean'], linewidth=2.0)
        if np.max(sd['std']) > 1e-8:
            ax.fill_between(sd['x_grid'], sd['lower'], sd['upper'], alpha=0.22)
        ax.scatter(sd['x_all'], sd['y_all'], alpha=0.55, zorder=3)
        _add_rug(ax, sd['x_all'])
        ax.set_xlabel(input_labels.get(input_name, input_name))
        ax.set_ylabel(output_labels.get(output_name, output_name))
        ax.grid(True, alpha=0.3)
    fig.suptitle(f'One output to many inputs: {output_labels.get(output_name, output_name)}', y=0.995)
    fig.tight_layout()
    return fig, slice_results
