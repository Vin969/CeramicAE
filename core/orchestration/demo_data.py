from itertools import islice, product
from typing import List

from configs.experiment_config import ExperimentConfig
from core.domain.experiment_record import ExperimentRecord


def _linspace_points(bounds, n_per_axis=3):
    """
    Internal helper to linspace points.

    Args:
        bounds (Any): Input value for bounds.
        n_per_axis (Any): Input value for n per axis.

    Returns:
        Any: Return value produced by linspace points.
    """
    axes = []
    for lo, hi in bounds:
        if n_per_axis == 1:
            axes.append([(lo + hi) / 2.0])
        else:
            step = (hi - lo) / (n_per_axis - 1)
            axes.append([lo + step * i for i in range(n_per_axis)])
    return product(*axes)


def build_demo_records(config: ExperimentConfig) -> List[ExperimentRecord]:
    """
    Build and return demo records.

    Args:
        config (ExperimentConfig): Input value for config.

    Returns:
        List[ExperimentRecord]: Return value produced by build demo records.
    """
    input_bounds = [config.input_bounds[name] for name in config.input_names]
    records: List[ExperimentRecord] = []
    for values in islice(_linspace_points(input_bounds, n_per_axis=3), 9):
        inputs = {name: float(val) for name, val in zip(config.input_names, values)}
        norm = []
        for name, val in inputs.items():
            lo, hi = config.input_bounds[name]
            span = hi - lo
            norm.append((val - lo) / span)
        total = sum(norm)
        square_sum = sum(v * v for v in norm)
        outputs = {}
        for j, out_name in enumerate(config.output_names):
            outputs[out_name] = float((j + 1) * 0.2 + 0.3 * total + 0.1 * square_sum + 0.05 * j * total)
        records.append(ExperimentRecord(inputs=inputs, outputs=outputs, notes=f"seed record {len(records)+1}"))
    return records
