from __future__ import annotations

from typing import Dict, Optional


def bounded01(value: float) -> float:
    """
    Return bounded01.

    Args:
        value (float): Input value for value.

    Returns:
        float: Return value produced by bounded01.
    """
    return max(0.0, min(1.0, float(value)))


def effect_strength_label(score: float) -> str:
    """
    Return effect strength label.

    Args:
        score (float): Input value for score.

    Returns:
        str: Return value produced by effect strength label.
    """
    s = bounded01(score)
    if s < 0.10:
        return 'Negligible'
    if s < 0.25:
        return 'Weak'
    if s < 0.50:
        return 'Moderate'
    if s < 0.75:
        return 'Strong'
    return 'Dominant'


def effect_strength_message(score: float, input_label: str, output_label: str) -> str:
    """
    Return effect strength message.

    Args:
        score (float): Input value for score.
        input_label (str): Input value for input label.
        output_label (str): Input value for output label.

    Returns:
        str: Return value produced by effect strength message.
    """
    label = effect_strength_label(score)
    if label == 'Negligible':
        return f'{input_label} appears to have little modeled influence on {output_label} in the current slice.'
    if label == 'Weak':
        return f'{input_label} appears to have a small modeled influence on {output_label}.'
    if label == 'Moderate':
        return f'{input_label} appears to meaningfully affect {output_label} and may be useful for tuning it.'
    if label == 'Strong':
        return f'{input_label} appears to be one of the main modeled drivers of {output_label}.'
    return f'{input_label} appears to dominate the modeled behavior of {output_label} in the current slice.'


def support_level_label(score: float) -> str:
    """
    Return support level label.

    Args:
        score (float): Input value for score.

    Returns:
        str: Return value produced by support level label.
    """
    s = bounded01(score)
    if s < 0.20:
        return 'Poor'
    if s < 0.40:
        return 'Limited'
    if s < 0.60:
        return 'Moderate'
    if s < 0.80:
        return 'Good'
    return 'Strong'


def support_level_message(score: float) -> str:
    """
    Return support level message.

    Args:
        score (float): Input value for score.

    Returns:
        str: Return value produced by support level message.
    """
    label = support_level_label(score)
    if label == 'Poor':
        return 'This estimate is weakly supported and likely reflects sparse data or extrapolation.'
    if label == 'Limited':
        return 'This estimate has limited support and should be interpreted cautiously.'
    if label == 'Moderate':
        return 'This estimate is reasonably supported by nearby samples.'
    if label == 'Good':
        return 'This estimate is well supported by the currently sampled region.'
    return 'This estimate is strongly supported by nearby data.'


def recommendation_mode_label(confidence: float) -> str:
    """
    Return recommendation mode label.

    Args:
        confidence (float): Input value for confidence.

    Returns:
        str: Return value produced by recommendation mode label.
    """
    c = bounded01(confidence)
    if c < 0.33:
        return 'Exploratory'
    if c < 0.67:
        return 'Balanced'
    return 'Exploitative'


def recommendation_message(confidence: float) -> str:
    """
    Return recommendation message.

    Args:
        confidence (float): Input value for confidence.

    Returns:
        str: Return value produced by recommendation message.
    """
    mode = recommendation_mode_label(confidence)
    if mode == 'Exploratory':
        return 'This recommendation explores a relatively weakly sampled region and should be treated as information-gathering.'
    if mode == 'Balanced':
        return 'This recommendation balances learning new behavior with staying near known operating conditions.'
    return 'This recommendation stays in a comparatively well-supported region and mainly exploits what the model already knows.'


def metric_quality_label(metric_name: str, value: float, target: Optional[float] = None) -> str:
    """
    Return metric quality label.

    Args:
        metric_name (str): Input value for metric name.
        value (float): Input value for value.
        target (Optional[float]): Input value for target.

    Returns:
        str: Return value produced by metric quality label.
    """
    v = float(value)
    if metric_name in {'square_coverage', 'diagonal_coverage', 'continuity_score', 'template_fill_ratio', 'layer_balance'}:
        if v < 0.40:
            return 'Poor'
        if v < 0.65:
            return 'Fair'
        if v < 0.85:
            return 'Good'
        return 'Strong'
    if metric_name == 'overspill_ratio':
        if v < 0.05:
            return 'Low overspill'
        if v < 0.15:
            return 'Moderate overspill'
        return 'High overspill'
    if metric_name == 'print_area_ratio':
        if v < 0.10:
            return 'Low area'
        if v < 0.25:
            return 'Moderate area'
        return 'High area'
    return 'Informational'


def metric_quality_message(metric_name: str, value: float, target: Optional[float] = None) -> str:
    """
    Return metric quality message.

    Args:
        metric_name (str): Input value for metric name.
        value (float): Input value for value.
        target (Optional[float]): Input value for target.

    Returns:
        str: Return value produced by metric quality message.
    """
    label = metric_quality_label(metric_name, value, target)
    if metric_name == 'overspill_ratio':
        if label == 'Low overspill':
            return 'Most detected material remains within the intended region.'
        if label == 'Moderate overspill':
            return 'Some material extends outside the intended path.'
        return 'A substantial amount of material appears outside the intended region.'
    if metric_name == 'continuity_score':
        if label == 'Poor':
            return 'The print appears fragmented or broken in the expected region.'
        if label == 'Fair':
            return 'The print is partially connected but still contains discontinuities.'
        if label == 'Good':
            return 'The print is mostly continuous with some remaining defects.'
        return 'The print is strongly connected in the expected region.'
    if metric_name in {'square_coverage', 'diagonal_coverage', 'template_fill_ratio'}:
        if label == 'Poor':
            return 'A large portion of the intended path appears unfilled.'
        if label == 'Fair':
            return 'The intended path is only partially filled.'
        if label == 'Good':
            return 'Most of the intended path appears to be filled.'
        return 'The intended path appears strongly filled.'
    if metric_name == 'layer_balance':
        if label == 'Poor':
            return 'The two layers appear highly imbalanced.'
        if label == 'Fair':
            return 'The two layers are somewhat imbalanced.'
        if label == 'Good':
            return 'The two layers appear reasonably balanced.'
        return 'The two layers appear well balanced.'
    if metric_name == 'print_area_ratio':
        return 'This is a coarse measure of how much of the cropped region is occupied by material.'
    return 'This value is available mainly for reference.'


def summarize_metric(metric_name: str, value: float, target: Optional[float] = None) -> Dict[str, str]:
    """
    Summarize and return metric.

    Args:
        metric_name (str): Input value for metric name.
        value (float): Input value for value.
        target (Optional[float]): Input value for target.

    Returns:
        Dict[str, str]: Return value produced by summarize metric.
    """
    return {
        'label': metric_quality_label(metric_name, value, target),
        'message': metric_quality_message(metric_name, value, target),
    }
