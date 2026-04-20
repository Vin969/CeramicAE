from dataclasses import replace
from typing import Dict

from configs.experiment_config import ExperimentConfig


CERAMIC_INPUT_BOUNDS: Dict[str, tuple[float, float]] = {
    "standoff_height_mm": (0.05, 2.00),
    "flat_axis_speed_mm_s": (5.0, 120.0),
    "extrusion_flow_pct": (50.0, 300.0),
    "mixture_quality_vol_pct": (30.0, 60.0),
    "dry_time_s": (0.0, 120.0),
    "interlayer_z_mm": (0.0, 2.0),
}

CERAMIC_INPUT_STEPS: Dict[str, float] = {
    "standoff_height_mm": 0.001,
    "flat_axis_speed_mm_s": 1.0,
    "extrusion_flow_pct": 1.0,
    "mixture_quality_vol_pct": 0.1,
    "dry_time_s": 1.0,
    "interlayer_z_mm": 0.001,
}

CERAMIC_INPUT_DECIMALS: Dict[str, int] = {
    "standoff_height_mm": 3,
    "flat_axis_speed_mm_s": 0,
    "extrusion_flow_pct": 0,
    "mixture_quality_vol_pct": 1,
    "dry_time_s": 0,
    "interlayer_z_mm": 3,
}

CERAMIC_INPUT_ROLES: Dict[str, str] = {
    "standoff_height_mm": "active",
    "flat_axis_speed_mm_s": "active",
    "extrusion_flow_pct": "active",
    "mixture_quality_vol_pct": "context",
    "dry_time_s": "active",
    "interlayer_z_mm": "active",
}


def make_single_layer_config() -> ExperimentConfig:
    """
    Build and return single layer config.

    Returns:
        ExperimentConfig: Return value produced by make single layer config.
    """
    names = [
        "standoff_height_mm",
        "flat_axis_speed_mm_s",
        "extrusion_flow_pct",
        "mixture_quality_vol_pct",
    ]
    return ExperimentConfig(
        experiment_type="single_layer",
        input_names=names,
        output_names=[
            "square_coverage",
            "overspill_ratio",
            "continuity_score",
        ],
        input_bounds={name: CERAMIC_INPUT_BOUNDS[name] for name in names},
        target_outputs={
            "square_coverage": 0.90,
            "overspill_ratio": 0.05,
            "continuity_score": 0.90,
        },
        quality_weights={
            "square_coverage": 1.50,
            "overspill_ratio": 1.50,
            "continuity_score": 1.25,
        },
        output_scales={
            "square_coverage": 0.10,
            "overspill_ratio": 0.05,
            "continuity_score": 0.10,
        },
        model_type="polynomial",
        controller_type="hybrid",
        n_grid=5,
        max_candidates=1200,
        movement_weight=0.05,
        uncertainty_weight=0.25,
        exploration_weight=0.20,
        polynomial_degree=2,
        polynomial_lambda=1e-3,
        input_steps={k: CERAMIC_INPUT_STEPS[k] for k in names},
        input_decimals={k: CERAMIC_INPUT_DECIMALS[k] for k in names},
        input_roles={k: CERAMIC_INPUT_ROLES[k] for k in names},
        setup_defaults={"nozzle_diameter_mm": 1.0, "exclude_skirt": True},
    )


def make_two_layer_config() -> ExperimentConfig:
    """
    Build and return two layer config.

    Returns:
        ExperimentConfig: Return value produced by make two layer config.
    """
    names = [
        "standoff_height_mm",
        "flat_axis_speed_mm_s",
        "extrusion_flow_pct",
        "mixture_quality_vol_pct",
        "dry_time_s",
        "interlayer_z_mm",
    ]
    return ExperimentConfig(
        experiment_type="two_layer",
        input_names=names,
        output_names=[
            "square_coverage",
            "diagonal_coverage",
            "overspill_ratio",
            "continuity_score",
        ],
        input_bounds={name: CERAMIC_INPUT_BOUNDS[name] for name in names},
        target_outputs={
            "square_coverage": 0.80,
            "diagonal_coverage": 0.75,
            "overspill_ratio": 0.05,
            "continuity_score": 0.85,
        },
        quality_weights={
            "square_coverage": 1.25,
            "diagonal_coverage": 1.25,
            "overspill_ratio": 1.50,
            "continuity_score": 1.00,
        },
        output_scales={
            "square_coverage": 0.12,
            "diagonal_coverage": 0.12,
            "overspill_ratio": 0.05,
            "continuity_score": 0.10,
        },
        model_type="polynomial",
        controller_type="hybrid",
        n_grid=4,
        max_candidates=1600,
        movement_weight=0.05,
        uncertainty_weight=0.30,
        exploration_weight=0.25,
        polynomial_degree=2,
        polynomial_lambda=1e-3,
        input_steps={k: CERAMIC_INPUT_STEPS[k] for k in names},
        input_decimals={k: CERAMIC_INPUT_DECIMALS[k] for k in names},
        input_roles={k: CERAMIC_INPUT_ROLES[k] for k in names},
        setup_defaults={"nozzle_diameter_mm": 1.0, "exclude_skirt": True},
    )


def with_runtime_choices(base: ExperimentConfig, model_type: str, controller_type: str, n_grid: int) -> ExperimentConfig:
    """
    Return with runtime choices.

    Args:
        base (ExperimentConfig): Input value for base.
        model_type (str): Input value for model type.
        controller_type (str): Input value for controller type.
        n_grid (int): Input value for n grid.

    Returns:
        ExperimentConfig: Return value produced by with runtime choices.
    """
    return replace(base, model_type=model_type, controller_type=controller_type, n_grid=n_grid)


def make_config_for_track(track_name: str) -> ExperimentConfig:
    """
    Build and return config for track.

    Args:
        track_name (str): Input value for track name.

    Returns:
        ExperimentConfig: Return value produced by make config for track.
    """
    track = (track_name or "two_layer").strip().lower()
    if track == "single_layer":
        return make_single_layer_config()
    if track == "two_layer":
        return make_two_layer_config()
    raise ValueError(f"Unsupported track: {track_name}")
