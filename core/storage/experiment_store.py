import json
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from core.domain.experiment_record import ExperimentRecord


class ExperimentStore:
    """Simple JSON-based storage for experiment records."""

    def __init__(self, filepath: str):
        """
        Initialize the instance with the provided configuration.

        Args:
            filepath (str): Input value for filepath.
        """
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)

    def save_records(self, records: List[ExperimentRecord]) -> None:
        """
        Save records.

        Args:
            records (List[ExperimentRecord]): Input value for records.

        Returns:
            None: Return value produced by save records.
        """
        data = [self._record_to_dict(r) for r in records]
        with self.filepath.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_records(self, experiment_type: Optional[str] = None) -> List[ExperimentRecord]:
        """
        Load and return records.

        Args:
            experiment_type (Optional[str]): Input value for experiment type.

        Returns:
            List[ExperimentRecord]: Return value produced by load records.
        """
        if not self.filepath.exists():
            return []
        with self.filepath.open("r", encoding="utf-8") as f:
            data = json.load(f)
        records = [self._dict_to_record(item) for item in data]
        if experiment_type:
            records = [r for r in records if r.matches_experiment_type(experiment_type)]
        return records

    def append_record(self, record: ExperimentRecord) -> None:
        """
        Return append record.

        Args:
            record (ExperimentRecord): Input value for record.

        Returns:
            None: Return value produced by append record.
        """
        records = self.load_records()
        records.append(record)
        self.save_records(records)

    @staticmethod
    def _record_to_dict(record: ExperimentRecord) -> dict:
        """
        Internal helper to record to dict.

        Args:
            record (ExperimentRecord): Input value for record.

        Returns:
            dict: Return value produced by record to dict.
        """
        return {
            "inputs": record.inputs,
            "outputs": record.outputs,
            "image_path": record.image_path,
            "timestamp": record.timestamp.isoformat(),
            "notes": record.notes,
            "metadata": record.metadata,
            "experiment_type": record.experiment_type,
        }

    @staticmethod
    def _dict_to_record(data: dict) -> ExperimentRecord:
        """
        Internal helper to dict to record.

        Args:
            data (dict): Input value for data.

        Returns:
            ExperimentRecord: Return value produced by dict to record.
        """
        timestamp = data.get("timestamp")
        parsed_timestamp = datetime.fromisoformat(timestamp) if timestamp else datetime.utcnow()
        metadata = data.get("metadata", {}) or {}
        experiment_type = data.get("experiment_type") or metadata.get("experiment_type") or "general"
        return ExperimentRecord(
            inputs=data.get("inputs", {}),
            outputs=data.get("outputs", {}),
            image_path=data.get("image_path"),
            timestamp=parsed_timestamp,
            notes=data.get("notes"),
            metadata=metadata,
            experiment_type=experiment_type,
        )
