from __future__ import annotations

from typing import Any, Dict, Optional

from configs.experiment_config import ExperimentConfig
from core.orchestration.ae_loop import run_ae_loop
from core.orchestration.ingest_sample import ingest_image_sample
from core.storage.experiment_store import ExperimentStore


class BackendService:
    """
    Backend service.
    """
    def __init__(self, store_path: str, artifact_dir: str):
        """
        Initialize the instance with the provided configuration.

        Args:
            store_path (str): Input value for store path.
            artifact_dir (str): Input value for artifact dir.
        """
        self.store = ExperimentStore(store_path)
        self.artifact_dir = artifact_dir

    def list_records(self, experiment_type: Optional[str] = None):
        """
        List and return records.

        Args:
            experiment_type (Optional[str]): Input value for experiment type.

        Returns:
            Any: Return value produced by list records.
        """
        return self.store.load_records(experiment_type=experiment_type)

    def ingest_sample(
        self,
        image_path: str,
        inputs: Dict[str, float],
        experiment_type: str,
        notes: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        reference_spec: Optional[Dict[str, Any]] = None,
    ):
        """
        Return ingest sample.

        Args:
            image_path (str): Input value for image path.
            inputs (Dict[str, float]): Input value for inputs.
            experiment_type (str): Input value for experiment type.
            notes (Optional[str]): Input value for notes.
            metadata (Optional[Dict[str, Any]]): Input value for metadata.
            reference_spec (Optional[Dict[str, Any]]): Input value for reference spec.

        Returns:
            Any: Return value produced by ingest sample.
        """
        return ingest_image_sample(
            store=self.store,
            image_path=image_path,
            inputs=inputs,
            experiment_type=experiment_type,
            artifact_dir=self.artifact_dir,
            notes=notes,
            metadata=metadata,
            reference_spec=reference_spec,
        )

    def recommend_next(self, config: ExperimentConfig):
        """
        Recommend and return next.

        Args:
            config (ExperimentConfig): Input value for config.

        Returns:
            Any: Return value produced by recommend next.
        """
        records = self.store.load_records(experiment_type=config.experiment_type)
        return run_ae_loop(records=records, config=config)

    def delete_record(self, experiment_type: str, record_index: int):
        """
        Delete record.

        Args:
            experiment_type (str): Input value for experiment type.
            record_index (int): Input value for record index.

        Returns:
            Any: Return value produced by delete record.
        """
        records = self.store.load_records(experiment_type=experiment_type)
        if record_index < 0 or record_index >= len(records):
            raise IndexError(f"Record index out of range: {record_index}")
        target = records[record_index]
        all_records = self.store.load_records()
        removed = False
        remaining = []
        for record in all_records:
            same_track = record.experiment_type == target.experiment_type
            same_time = record.timestamp == target.timestamp
            same_image = record.image_path == target.image_path
            if same_track and same_time and same_image and not removed:
                removed = True
                continue
            remaining.append(record)
        self.store.save_records(remaining)

    def reset(self, experiment_type: Optional[str] = None):
        """
        Reset the requested result.

        Args:
            experiment_type (Optional[str]): Input value for experiment type.

        Returns:
            Any: Return value produced by reset.
        """
        if experiment_type is None:
            self.store.save_records([])
            return
        remaining = [r for r in self.store.load_records() if r.experiment_type != experiment_type]
        self.store.save_records(remaining)
