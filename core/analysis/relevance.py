from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs.experiment_config import ExperimentConfig
from core.analysis.model_slice_plot import compute_model_slice_data, default_fixed_inputs, supported_input_range
from core.domain.experiment_record import ExperimentRecord


def compute_relevance_matrix(
    model,
    config: ExperimentConfig,
    records: List[ExperimentRecord],
    fixed_inputs: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Compute and return relevance matrix.

    Args:
        model (Any): Input value for model.
        config (ExperimentConfig): Input value for config.
        records (List[ExperimentRecord]): Input value for records.
        fixed_inputs (Optional[Dict[str, float]]): Input value for fixed inputs.

    Returns:
        pd.DataFrame: Return value produced by compute relevance matrix.
    """
    fixed_inputs = fixed_inputs or default_fixed_inputs(config, records)
    rows = []
    for input_name in config.input_names:
        supported = supported_input_range(records, config, input_name)
        row = {'input_name': input_name}
        for output_name in config.output_names:
            if supported is None:
                row[output_name] = np.nan
                continue
            sd = compute_model_slice_data(
                model=model,
                config=config,
                records=records,
                varied_input=input_name,
                output_name=output_name,
                fixed_inputs=fixed_inputs,
            )
            output_range = max(float(np.max(sd['y_all']) - np.min(sd['y_all'])), 1e-8)
            effect = float(np.max(sd['mean']) - np.min(sd['mean']))
            row[output_name] = min(effect / output_range, 1.0)
        rows.append(row)
    df = pd.DataFrame(rows).set_index('input_name')
    return df


def build_relevance_heatmap(df: pd.DataFrame, input_labels: Dict[str, str], output_labels: Dict[str, str]):
    """
    Build and return relevance heatmap.

    Args:
        df (pd.DataFrame): Input value for df.
        input_labels (Dict[str, str]): Input value for input labels.
        output_labels (Dict[str, str]): Input value for output labels.

    Returns:
        Any: Return value produced by build relevance heatmap.
    """
    plot_df = df.copy()
    fig, ax = plt.subplots(figsize=(1.6 * max(2, plot_df.shape[1]) + 2.5, 0.7 * max(2, plot_df.shape[0]) + 2.5))
    arr = plot_df.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(arr)
    im = ax.imshow(masked, aspect='auto', vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(plot_df.shape[1]))
    ax.set_xticklabels([output_labels.get(c, c) for c in plot_df.columns], rotation=20, ha='right')
    ax.set_yticks(np.arange(plot_df.shape[0]))
    ax.set_yticklabels([input_labels.get(idx, idx) for idx in plot_df.index])
    ax.set_title('Normalized relevance matrix')
    for i in range(plot_df.shape[0]):
        for j in range(plot_df.shape[1]):
            value = plot_df.iloc[i, j]
            if pd.isna(value):
                text = '—'
                color = 'black'
            else:
                text = f'{value:.2f}'
                color = 'white' if value > 0.55 else 'black'
            ax.text(j, i, text, ha='center', va='center', color=color, fontsize=9)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Normalized effect strength')
    fig.tight_layout()
    return fig


def build_output_relevance_bars(df: pd.DataFrame, output_name: str, input_labels: Dict[str, str], output_labels: Dict[str, str]):
    """
    Build and return output relevance bars.

    Args:
        df (pd.DataFrame): Input value for df.
        output_name (str): Input value for output name.
        input_labels (Dict[str, str]): Input value for input labels.
        output_labels (Dict[str, str]): Input value for output labels.

    Returns:
        Any: Return value produced by build output relevance bars.
    """
    values = df[output_name].dropna().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.55 * len(values) + 1.8)))
    ax.barh(range(len(values)), values.values)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels([input_labels.get(idx, idx) for idx in values.index])
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel('Normalized relevance')
    ax.set_title(f'Input relevance for {output_labels.get(output_name, output_name)}')
    ax.grid(True, axis='x', alpha=0.3)
    fig.tight_layout()
    return fig


def build_input_relevance_bars(df: pd.DataFrame, input_name: str, input_labels: Dict[str, str], output_labels: Dict[str, str]):
    """
    Build and return input relevance bars.

    Args:
        df (pd.DataFrame): Input value for df.
        input_name (str): Input value for input name.
        input_labels (Dict[str, str]): Input value for input labels.
        output_labels (Dict[str, str]): Input value for output labels.

    Returns:
        Any: Return value produced by build input relevance bars.
    """
    values = df.loc[input_name].dropna().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.55 * len(values) + 1.8)))
    ax.barh(range(len(values)), values.values)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels([output_labels.get(idx, idx) for idx in values.index])
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel('Normalized relevance')
    ax.set_title(f'Output relevance for {input_labels.get(input_name, input_name)}')
    ax.grid(True, axis='x', alpha=0.3)
    fig.tight_layout()
    return fig
