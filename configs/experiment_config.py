from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Any


@dataclass
class ExperimentConfig:
    """
    Configuration object for experiment config.
    """
    input_names: List[str]
    output_names: List[str]
    input_bounds: Dict[str, Tuple[float, float]]
    target_outputs: Dict[str, float]
    quality_weights: Dict[str, float]
    output_scales: Dict[str, float]

    model_type: str = "polynomial"
    controller_type: str = "mpc"
    experiment_type: str = "general"

    n_grid: int = 5
    max_candidates: int = 2000
    random_seed: int = 7

    movement_weight: float = 0.05
    uncertainty_weight: float = 0.5
    exploration_weight: float = 0.5

    polynomial_degree: int = 2
    polynomial_lambda: float = 1e-3

    gp_noise_level: float = 1e-6
    gp_n_restarts_optimizer: int = 1
    gp_normalize_y: bool = True

    nn_hidden_units: int = 16
    nn_alpha: float = 1e-4
    nn_learning_rate_init: float = 1e-3
    nn_max_iter: int = 3000

    input_steps: Dict[str, float] = field(default_factory=dict)
    input_decimals: Dict[str, int] = field(default_factory=dict)
    input_roles: Dict[str, str] = field(default_factory=dict)
    setup_defaults: Dict[str, Any] = field(default_factory=dict)


def make_demo_config() -> ExperimentConfig:
    """
    Build and return demo config.

    Returns:
        ExperimentConfig: Return value produced by make demo config.
    """
    return ExperimentConfig(
        input_names=["a", "b", "c"],
        output_names=["y1", "y2"],
        input_bounds={"a": (0.0, 4.0), "b": (1.0, 5.0), "c": (2.0, 6.0)},
        target_outputs={"y1": 0.4, "y2": 1.1},
        quality_weights={"y1": 1.0, "y2": 1.0},
        output_scales={"y1": 1.0, "y2": 1.0},
        model_type="gp",
        controller_type="hybrid",
        n_grid=7,
        max_candidates=500,
        movement_weight=0.05,
        uncertainty_weight=0.5,
        exploration_weight=0.25,
    )
