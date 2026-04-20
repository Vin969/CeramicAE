from __future__ import annotations

import re
from typing import Dict, Optional


FLOAT_PATTERN = r"([0-9]+(?:\.[0-9]+)?)"


class FilenameParseError(ValueError):
    """
    Exception raised for filename parse error.
    """
    pass



def _normalized_name(name: str) -> str:
    """
    Internal helper to normalized name.

    Args:
        name (str): Input value for name.

    Returns:
        str: Return value produced by normalized name.
    """
    cleaned = (name or "").lower().strip()
    cleaned = re.sub(r"\.[a-z0-9]{1,6}$", "", cleaned)
    cleaned = cleaned.replace("_", " ")
    cleaned = cleaned.replace("mm:s", "mm/s")
    cleaned = cleaned.replace("mms", "mm/s")
    cleaned = cleaned.replace("mm per s", "mm/s")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned



def infer_experiment_type_from_filename(name: str) -> str:
    """
    Infer and return experiment type from filename.

    Args:
        name (str): Input value for name.

    Returns:
        str: Return value produced by infer experiment type from filename.
    """
    normalized = _normalized_name(name)
    has_dry = bool(re.search(FLOAT_PATTERN + r"\s*sec", normalized))
    has_interlayer = bool(re.search(r"sec.*?" + FLOAT_PATTERN + r"\s*mm\s*$", normalized))
    return "two_layer" if has_dry and has_interlayer else "single_layer"



def parse_inputs_from_filename(name: str, experiment_type: Optional[str] = None) -> Dict[str, float]:
    """
    Parse and return inputs from filename.

    Args:
        name (str): Input value for name.
        experiment_type (Optional[str]): Input value for experiment type.

    Returns:
        Dict[str, float]: Return value produced by parse inputs from filename.
    """
    normalized = _normalized_name(name)
    track = experiment_type or infer_experiment_type_from_filename(name)

    standoff_match = re.search(FLOAT_PATTERN + r"\s*mm", normalized)
    speed_match = re.search(FLOAT_PATTERN + r"\s*mm/s", normalized)
    mix_match = re.search(FLOAT_PATTERN + r"\s*vol%", normalized)
    flow_match = re.search(FLOAT_PATTERN + r"\s*%(?![a-z])", normalized)
    dry_match = re.search(FLOAT_PATTERN + r"\s*sec", normalized)
    interlayer_match = re.search(r"sec.*?" + FLOAT_PATTERN + r"\s*mm\s*$", normalized)

    parsed: Dict[str, float] = {}
    if standoff_match:
        parsed["standoff_height_mm"] = float(standoff_match.group(1))
    if speed_match:
        parsed["flat_axis_speed_mm_s"] = float(speed_match.group(1))
    if mix_match:
        parsed["mixture_quality_vol_pct"] = float(mix_match.group(1))
    if flow_match:
        parsed["extrusion_flow_pct"] = float(flow_match.group(1))
    if dry_match:
        parsed["dry_time_s"] = float(dry_match.group(1))
    if interlayer_match:
        parsed["interlayer_z_mm"] = float(interlayer_match.group(1))

    required = [
        "standoff_height_mm",
        "flat_axis_speed_mm_s",
        "extrusion_flow_pct",
        "mixture_quality_vol_pct",
    ]
    if track == "two_layer":
        required.extend(["dry_time_s", "interlayer_z_mm"])

    missing = [k for k in required if k not in parsed]
    if missing:
        raise FilenameParseError(
            f"Could not parse {', '.join(missing)} from filename: {name}"
        )
    return parsed
