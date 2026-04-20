from dataclasses import dataclass, field
from typing import Dict, Optional, Any
from datetime import datetime


@dataclass
class ExperimentRecord:
    """
    Generic experiment record.

    experiment_type:
        Logical track for the experiment, e.g. ``single_layer`` or ``two_layer``.

    inputs:
        User-defined experimental input variables.

    outputs:
        Measured or inferred experimental outputs.

    metadata:
        Optional extra information that does not belong directly in inputs/outputs.
    """

    inputs: Dict[str, float]
    outputs: Dict[str, float] = field(default_factory=dict)

    image_path: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)
    notes: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    experiment_type: str = "general"

    def is_complete(self) -> bool:
        """
        Return is complete.

        Returns:
            bool: Return value produced by is complete.
        """
        return len(self.outputs) > 0

    def has_required_outputs(self, required_output_names: list[str]) -> bool:
        """
        Return has required outputs.

        Args:
            required_output_names (list[str]): Input value for required output names.

        Returns:
            bool: Return value produced by has required outputs.
        """
        return all(
            name in self.outputs and self.outputs[name] is not None
            for name in required_output_names
        )

    def get_input_vector(self, input_names: list[str]) -> list[float]:
        """
        Return get input vector.

        Args:
            input_names (list[str]): Input value for input names.

        Returns:
            list[float]: Return value produced by get input vector.
        """
        return [float(self.inputs[name]) for name in input_names]

    def get_output_vector(self, output_names: list[str]) -> list[float]:
        """
        Return get output vector.

        Args:
            output_names (list[str]): Input value for output names.

        Returns:
            list[float]: Return value produced by get output vector.
        """
        return [float(self.outputs[name]) for name in output_names]

    def matches_experiment_type(self, experiment_type: Optional[str]) -> bool:
        """
        Return matches experiment type.

        Args:
            experiment_type (Optional[str]): Input value for experiment type.

        Returns:
            bool: Return value produced by matches experiment type.
        """
        if not experiment_type:
            return True
        return self.experiment_type == experiment_type

    def __repr__(self) -> str:
        """
        Return a readable string representation of the instance.

        Returns:
            str: Return value produced by repr.
        """
        return (
            f"ExperimentRecord("
            f"experiment_type={self.experiment_type!r}, "
            f"inputs={self.inputs}, "
            f"outputs={self.outputs}, "
            f"image_path={self.image_path})"
        )
