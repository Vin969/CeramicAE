from typing import List, Tuple
import numpy as np

from core.domain.experiment_record import ExperimentRecord


def filter_complete_records(
    records: List[ExperimentRecord],
    required_output_names: List[str],
) -> List[ExperimentRecord]:
    """
    Keep only records that contain all required outputs.
    """
    return [
        r for r in records
        if r.has_required_outputs(required_output_names)
    ]


def build_input_matrix(
    records: List[ExperimentRecord],
    input_names: List[str],
) -> np.ndarray:
    """
    Build input matrix X with shape (n_samples, n_inputs)
    """
    return np.array(
        [r.get_input_vector(input_names) for r in records],
        dtype=float,
    )


def build_output_matrix(
    records: List[ExperimentRecord],
    output_names: List[str],
) -> np.ndarray:
    """
    Build output matrix Y with shape (n_samples, n_outputs)
    """
    return np.array(
        [r.get_output_vector(output_names) for r in records],
        dtype=float,
    )


def build_dataset(
    records: List[ExperimentRecord],
    input_names: List[str],
    output_names: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build dataset (X, Y) from experiment records.

    Parameters
    ----------
    input_names : list[str]
        Names of input variables to extract
    output_names : list[str]
        Names of output variables to extract
    """
    valid_records = filter_complete_records(records, output_names)

    if len(valid_records) == 0:
        raise ValueError("No valid records with required outputs.")

    X = build_input_matrix(valid_records, input_names)
    Y = build_output_matrix(valid_records, output_names)

    return X, Y