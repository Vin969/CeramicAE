from dataclasses import dataclass
from typing import List

from configs.experiment_config import ExperimentConfig
from core.control.base_controller import Recommendation
from core.control.bayesian_controller import BayesianController
from core.control.hybrid_controller import HybridController
from core.control.mpc_controller import MPCController
from core.datasets.dataset_builder import build_dataset, filter_complete_records
from core.domain.experiment_record import ExperimentRecord
from core.models.gaussian_process_model import GaussianProcessModel
from core.models.neural_network_model import NeuralNetworkModel
from core.models.polynomial_model import PolynomialModel


@dataclass
class AELoopResult:
    """
    Container for ae loop result data.
    """
    model_summary: str
    recommendation: Recommendation
    n_records: int
    n_complete_records: int
    input_names: List[str]
    output_names: List[str]
    model_type: str
    controller_type: str



def _build_model(config: ExperimentConfig):
    """
    Internal helper to build model.

    Args:
        config (ExperimentConfig): Input value for config.

    Returns:
        Any: Return value produced by build model.
    """
    model_type = config.model_type.lower()
    if model_type == 'polynomial':
        return PolynomialModel(degree=config.polynomial_degree, lam=config.polynomial_lambda)
    if model_type in {'gp', 'gaussian_process', 'gaussian-process'}:
        return GaussianProcessModel(
            input_names=config.input_names,
            noise_level=config.gp_noise_level,
            n_restarts_optimizer=config.gp_n_restarts_optimizer,
            normalize_y=config.gp_normalize_y,
        )
    if model_type in {'nn', 'neural_network', 'neural-network', 'mlp'}:
        return NeuralNetworkModel(
            input_names=config.input_names,
            hidden_layer_sizes=(config.nn_hidden_units,),
            alpha=config.nn_alpha,
            learning_rate_init=config.nn_learning_rate_init,
            max_iter=config.nn_max_iter,
            random_state=config.random_seed,
        )
    raise ValueError(f"Unsupported model_type: {config.model_type}")



def _build_controller(config: ExperimentConfig, model, X, Y):
    """
    Internal helper to build controller.

    Args:
        config (ExperimentConfig): Input value for config.
        model (Any): Input value for model.
        X (Any): Input value for x.
        Y (Any): Input value for y.

    Returns:
        Any: Return value produced by build controller.
    """
    common_kwargs = dict(
        model=model,
        input_names=config.input_names,
        output_names=config.output_names,
        input_bounds=config.input_bounds,
        target_outputs=config.target_outputs,
        observed_inputs=X,
        previous_input=X[-1],
        n_grid=config.n_grid,
        max_candidates=config.max_candidates,
        random_seed=config.random_seed,
        quality_weights=config.quality_weights,
        output_scales=config.output_scales,
        movement_weight=config.movement_weight,
        input_steps=config.input_steps,
        input_decimals=config.input_decimals,
        input_roles=config.input_roles,
    )
    controller_type = config.controller_type.lower()
    if controller_type == 'mpc':
        return MPCController(**common_kwargs, uncertainty_weight=config.uncertainty_weight)
    if controller_type in {'bayesian', 'bo', 'bayesopt', 'bayesian_optimization'}:
        return BayesianController(**common_kwargs, observed_outputs=Y, exploration_weight=config.exploration_weight)
    if controller_type == 'hybrid':
        return HybridController(
            **common_kwargs,
            observed_outputs=Y,
            uncertainty_weight=config.uncertainty_weight,
            exploration_weight=config.exploration_weight,
        )
    raise ValueError(f"Unsupported controller_type: {config.controller_type}")



def run_ae_loop(records: List[ExperimentRecord], config: ExperimentConfig) -> AELoopResult:
    """
    Run ae loop.

    Args:
        records (List[ExperimentRecord]): Input value for records.
        config (ExperimentConfig): Input value for config.

    Returns:
        AELoopResult: Return value produced by run ae loop.
    """
    complete_records = filter_complete_records(records, config.output_names)
    if len(complete_records) == 0:
        raise ValueError("No complete records available for AE loop.")
    X, Y = build_dataset(records=complete_records, input_names=config.input_names, output_names=config.output_names)
    model = _build_model(config)
    model.fit(X, Y, input_names=config.input_names)
    controller = _build_controller(config, model, X, Y)
    recommendation = controller.recommend_next()
    return AELoopResult(
        model_summary=model.summary(),
        recommendation=recommendation,
        n_records=len(records),
        n_complete_records=len(complete_records),
        input_names=list(config.input_names),
        output_names=list(config.output_names),
        model_type=config.model_type,
        controller_type=config.controller_type,
    )
