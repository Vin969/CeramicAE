from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

from core.domain.experiment_record import ExperimentRecord
from configs.experiment_config import ExperimentConfig
from core.models.gaussian_process_model import GaussianProcessModel


def _build_input_matrix(
    records: List[ExperimentRecord],
    input_names: List[str],
) -> np.ndarray:
    """
    Internal helper to build input matrix.

    Args:
        records (List[ExperimentRecord]): Input value for records.
        input_names (List[str]): Input value for input names.

    Returns:
        np.ndarray: Return value produced by build input matrix.
    """
    return np.array(
        [[float(r.inputs[name]) for name in input_names] for r in records],
        dtype=float,
    )


def _build_output_matrix(
    records: List[ExperimentRecord],
    output_names: List[str],
) -> np.ndarray:
    """
    Internal helper to build output matrix.

    Args:
        records (List[ExperimentRecord]): Input value for records.
        output_names (List[str]): Input value for output names.

    Returns:
        np.ndarray: Return value produced by build output matrix.
    """
    return np.array(
        [[float(r.outputs[name]) for name in output_names] for r in records],
        dtype=float,
    )


def _default_fixed_point(config: ExperimentConfig) -> Dict[str, float]:
    """
    Internal helper to default fixed point.

    Args:
        config (ExperimentConfig): Input value for config.

    Returns:
        Dict[str, float]: Return value produced by default fixed point.
    """
    fixed = {}
    for name in config.input_names:
        low, high = config.bounds[name]
        fixed[name] = 0.5 * (low + high)
    return fixed


def plot_gp_slice(
    model: GaussianProcessModel,
    config: ExperimentConfig,
    records: List[ExperimentRecord],
    varied_input: str,
    output_name: str,
    fixed_inputs: Optional[Dict[str, float]] = None,
    n_points: int = 200,
    uncertainty_scale: float = 2.0,
    overlay_tolerance_fraction: float = 0.10,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot a 1D GP slice:
      - vary one input
      - hold all others fixed
      - show GP mean +/- uncertainty
      - overlay nearby observed points

    Parameters
    ----------
    model:
        Fitted GaussianProcessModel.
    config:
        ExperimentConfig containing input/output names and bounds.
    records:
        Existing experiment records.
    varied_input:
        Input variable to vary on the x-axis.
    output_name:
        Output metric to plot.
    fixed_inputs:
        Dict of held-fixed values for the other inputs.
        If None, uses the midpoint of each bound.
    n_points:
        Number of x samples along the slice.
    uncertainty_scale:
        Typically 1.0 or 2.0 for +/- sigma band.
    overlay_tolerance_fraction:
        Fraction of each held-fixed variable range used when deciding
        which observed points are "close enough" to overlay.
    save_path:
        Optional file path for saving.
    show:
        Whether to call plt.show().
    """
    if varied_input not in config.input_names:
        raise ValueError(f"Unknown varied_input: {varied_input}")

    if output_name not in config.output_names:
        raise ValueError(f"Unknown output_name: {output_name}")

    if fixed_inputs is None:
        fixed_inputs = _default_fixed_point(config)
    else:
        fixed_inputs = dict(fixed_inputs)

    input_names = config.input_names
    output_names = config.output_names
    output_idx = output_names.index(output_name)
    varied_idx = input_names.index(varied_input)

    x_low, x_high = config.bounds[varied_input]
    x_grid = np.linspace(x_low, x_high, n_points)

    X_slice = []
    for x in x_grid:
        row = []
        for name in input_names:
            if name == varied_input:
                row.append(float(x))
            else:
                row.append(float(fixed_inputs[name]))
        X_slice.append(row)

    X_slice = np.asarray(X_slice, dtype=float)

    mean, std = model.predict(X_slice, return_std=True)
    mean_1d = mean[:, output_idx]
    std_1d = std[:, output_idx]

    lower = mean_1d - uncertainty_scale * std_1d
    upper = mean_1d + uncertainty_scale * std_1d

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(x_grid, mean_1d, label="GP mean")
    ax.fill_between(
        x_grid,
        lower,
        upper,
        alpha=0.25,
        label=f"±{uncertainty_scale:.1f}σ",
    )

    # Overlay observed points near the slice
    if records:
        X_obs = _build_input_matrix(records, input_names)
        Y_obs = _build_output_matrix(records, output_names)

        keep_mask = np.ones(len(records), dtype=bool)

        for j, name in enumerate(input_names):
            if name == varied_input:
                continue

            low, high = config.bounds[name]
            tol = overlay_tolerance_fraction * (high - low)
            fixed_val = fixed_inputs[name]

            keep_mask &= np.abs(X_obs[:, j] - fixed_val) <= tol

        X_near = X_obs[keep_mask]
        Y_near = Y_obs[keep_mask]

        if len(X_near) > 0:
            ax.scatter(
                X_near[:, varied_idx],
                Y_near[:, output_idx],
                label="Observed nearby points",
                zorder=3,
            )

    title_fixed = ", ".join(
        f"{k}={v:.3f}" for k, v in fixed_inputs.items() if k != varied_input
    )

    ax.set_title(f"GP slice: {output_name} vs {varied_input}\n({title_fixed})")
    ax.set_xlabel(varied_input)
    ax.set_ylabel(output_name)
    ax.grid(True, alpha=0.3)
    ax.legend()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    return fig, ax