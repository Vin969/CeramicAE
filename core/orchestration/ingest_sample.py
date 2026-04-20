from __future__ import annotations

from typing import Any, Dict, Optional

from core.domain.experiment_record import ExperimentRecord
from core.metrics.image_processor import record_from_image
from core.storage.experiment_store import ExperimentStore



def ingest_image_sample(
    store: ExperimentStore,
    image_path: str,
    inputs: Dict[str, float],
    experiment_type: str,
    artifact_dir: Optional[str] = None,
    notes: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    reference_spec: Optional[Dict[str, Any]] = None,
) -> ExperimentRecord:
    """
    Return ingest image sample.

    Args:
        store (ExperimentStore): Input value for store.
        image_path (str): Input value for image path.
        inputs (Dict[str, float]): Input value for inputs.
        experiment_type (str): Input value for experiment type.
        artifact_dir (Optional[str]): Input value for artifact dir.
        notes (Optional[str]): Input value for notes.
        metadata (Optional[Dict[str, Any]]): Input value for metadata.
        reference_spec (Optional[Dict[str, Any]]): Input value for reference spec.

    Returns:
        ExperimentRecord: Return value produced by ingest image sample.
    """
    record = record_from_image(
        image_path=image_path,
        inputs=inputs,
        experiment_type=experiment_type,
        artifact_dir=artifact_dir,
        notes=notes,
        metadata=metadata,
        reference_spec=reference_spec,
    )
    store.append_record(record)
    return record
