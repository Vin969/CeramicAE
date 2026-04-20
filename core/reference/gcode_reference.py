from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion


@dataclass
class ParsedGCode:
    """
    Parsed g code.
    """
    layers: List[int]
    segments_by_layer: Dict[int, List[Tuple[float, float, float, float]]]
    bbox_xy: Tuple[float, float, float, float]
    available_types: List[str]
    filtered_segment_count: int
    total_segment_count: int
    metadata: Dict[str, float | int | str]


def _parse_tokens(line: str) -> Dict[str, float]:
    """
    Internal helper to parse tokens.

    Args:
        line (str): Input value for line.

    Returns:
        Dict[str, float]: Return value produced by parse tokens.
    """
    out: Dict[str, float] = {}
    for token in line.split():
        if len(token) < 2:
            continue
        key = token[0].upper()
        if key not in {"X", "Y", "Z", "E", "F"}:
            continue
        try:
            out[key] = float(token[1:])
        except ValueError:
            continue
    return out


def _normalize_types(include_types: Optional[Sequence[str]]) -> Optional[set[str]]:
    """
    Internal helper to normalize types.

    Args:
        include_types (Optional[Sequence[str]]): Input value for include types.

    Returns:
        Optional[set[str]]: Return value produced by normalize types.
    """
    if include_types is None:
        return None
    return {str(v).strip().upper() for v in include_types if str(v).strip()}


@lru_cache(maxsize=64)
def _parse_gcode_segments_cached(
    gcode_path: str,
    layers_key: Optional[Tuple[int, ...]],
    exclude_skirt: bool,
    include_types_key: Optional[Tuple[str, ...]],
    path_window_key: Optional[Tuple[float, float]],
) -> ParsedGCode:
    """
    Internal helper to parse gcode segments cached.

    Args:
        gcode_path (str): Input value for gcode path.
        layers_key (Optional[Tuple[int, ...]]): Input value for layers key.
        exclude_skirt (bool): Input value for exclude skirt.
        include_types_key (Optional[Tuple[str, ...]]): Input value for include types key.
        path_window_key (Optional[Tuple[float, float]]): Input value for path window key.

    Returns:
        ParsedGCode: Return value produced by parse gcode segments cached.
    """
    path = Path(gcode_path)
    wanted_layers = None if layers_key is None else set(layers_key)
    wanted_types = None if include_types_key is None else set(include_types_key)
    current_layer = -1
    current_type = ""
    x = y = z = e = 0.0
    all_segments: List[Tuple[int, str, Tuple[float, float, float, float]]] = []
    types_seen: set[str] = set()
    metadata: Dict[str, float | int | str] = {}

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(';'):
                comment = line[1:].replace('\\n', '\n')
                for meta_line in comment.splitlines():
                    if '=' in meta_line:
                        raw_key, raw_val = meta_line.split('=', 1)
                    elif ':' in meta_line:
                        raw_key, raw_val = meta_line.split(':', 1)
                    else:
                        continue
                    key = raw_key.strip().lower()
                    if key.startswith('setting_') and ' ' in key:
                        key = key.split(' ', 1)[1].strip()
                    val = raw_val.strip().rstrip('\\')
                    try:
                        metadata[key] = float(val)
                    except ValueError:
                        metadata[key] = val
            if line.startswith(';LAYER:'):
                try:
                    current_layer = int(line.split(':', 1)[1].strip())
                except ValueError:
                    pass
                continue
            if line.startswith(';TYPE:'):
                current_type = line.split(':', 1)[1].strip().upper()
                types_seen.add(current_type)
                continue
            if line.startswith(';'):
                continue
            if not (line.startswith('G0') or line.startswith('G1')):
                continue
            tokens = _parse_tokens(line)
            new_x = tokens.get('X', x)
            new_y = tokens.get('Y', y)
            new_z = tokens.get('Z', z)
            new_e = tokens.get('E', e)
            moved_xy = (abs(new_x - x) > 1e-9) or (abs(new_y - y) > 1e-9)
            extruding = ('E' in tokens) and (new_e > e + 1e-9) and moved_xy
            if extruding and current_layer >= 0:
                all_segments.append((current_layer, current_type or 'UNKNOWN', (x, y, new_x, new_y)))
            x, y, z, e = new_x, new_y, new_z, new_e

    total_segment_count = len(all_segments)
    if path_window_key is not None and total_segment_count > 0:
        start_frac = max(0.0, min(1.0, float(path_window_key[0])))
        end_frac = max(start_frac, min(1.0, float(path_window_key[1])))
        start_idx = int(np.floor(start_frac * total_segment_count))
        end_idx = int(np.ceil(end_frac * total_segment_count))
        all_segments = all_segments[start_idx:end_idx]

    segments_by_layer: Dict[int, List[Tuple[float, float, float, float]]] = {}
    xy_points: List[Tuple[float, float]] = []
    filtered_count = 0
    for layer, seg_type, seg in all_segments:
        layer_ok = wanted_layers is None or layer in wanted_layers
        skirt_ok = not (exclude_skirt and 'SKIRT' in seg_type)
        type_ok = wanted_types is None or seg_type in wanted_types
        if not (layer_ok and skirt_ok and type_ok):
            continue
        segments_by_layer.setdefault(layer, []).append(seg)
        x0, y0, x1, y1 = seg
        xy_points.extend([(x0, y0), (x1, y1)])
        filtered_count += 1

    if xy_points:
        xs = np.array([p[0] for p in xy_points], dtype=float)
        ys = np.array([p[1] for p in xy_points], dtype=float)
        bbox = (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max()))
    else:
        bbox = (0.0, 1.0, 0.0, 1.0)
    return ParsedGCode(
        layers=sorted(segments_by_layer.keys()),
        segments_by_layer=segments_by_layer,
        bbox_xy=bbox,
        available_types=sorted(types_seen),
        filtered_segment_count=filtered_count,
        total_segment_count=total_segment_count,
        metadata=metadata,
    )


def parse_gcode_segments(
    gcode_path: str,
    layers: Optional[Iterable[int]] = None,
    exclude_skirt: bool = True,
    include_types: Optional[Sequence[str]] = None,
    path_window: Optional[Tuple[float, float]] = None,
) -> ParsedGCode:
    """
    Parse and return gcode segments.

    Args:
        gcode_path (str): Input value for gcode path.
        layers (Optional[Iterable[int]]): Input value for layers.
        exclude_skirt (bool): Input value for exclude skirt.
        include_types (Optional[Sequence[str]]): Input value for include types.
        path_window (Optional[Tuple[float, float]]): Input value for path window.

    Returns:
        ParsedGCode: Return value produced by parse gcode segments.
    """
    layers_key = None if layers is None else tuple(sorted(int(v) for v in layers))
    types = _normalize_types(include_types)
    include_types_key = None if types is None else tuple(sorted(types))
    path_window_key = None if path_window is None else (float(path_window[0]), float(path_window[1]))
    return _parse_gcode_segments_cached(
        str(gcode_path),
        layers_key,
        bool(exclude_skirt),
        include_types_key,
        path_window_key,
    )


def _map_xy_to_pixels(
    x: float,
    y: float,
    bbox_xy: Tuple[float, float, float, float],
    width: int,
    height: int,
    padding_px: int = 12,
) -> Tuple[float, float, float]:
    """
    Internal helper to map xy to pixels.

    Args:
        x (float): Input value for x.
        y (float): Input value for y.
        bbox_xy (Tuple[float, float, float, float]): Input value for bbox xy.
        width (int): Input value for width.
        height (int): Input value for height.
        padding_px (int): Input value for padding px.

    Returns:
        Tuple[float, float, float]: Return value produced by map xy to pixels.
    """
    xmin, xmax, ymin, ymax = bbox_xy
    dx = max(xmax - xmin, 1e-6)
    dy = max(ymax - ymin, 1e-6)
    usable_w = max(width - 2 * padding_px, 1)
    usable_h = max(height - 2 * padding_px, 1)
    scale = min(usable_w / dx, usable_h / dy)
    x_px = padding_px + (x - xmin) * scale
    y_px = height - padding_px - (y - ymin) * scale
    return float(x_px), float(y_px), float(scale)


def _draw_dotted_line(draw: ImageDraw.ImageDraw, p0: Tuple[float, float], p1: Tuple[float, float], fill, width: int = 1, dash_px: float = 7.0, gap_px: float = 5.0):
    """
    Internal helper to draw dotted line.

    Args:
        draw (ImageDraw.ImageDraw): Input value for draw.
        p0 (Tuple[float, float]): Input value for p0.
        p1 (Tuple[float, float]): Input value for p1.
        fill (Any): Input value for fill.
        width (int): Input value for width.
        dash_px (float): Input value for dash px.
        gap_px (float): Input value for gap px.

    Returns:
        Any: Return value produced by draw dotted line.
    """
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    dist = float(np.hypot(dx, dy))
    if dist <= 1e-6:
        return
    step = dash_px + gap_px
    n = max(1, int(np.ceil(dist / step)))
    ux = dx / dist
    uy = dy / dist
    for i in range(n):
        start = i * step
        end = min(start + dash_px, dist)
        if end <= start:
            continue
        sx = x0 + ux * start
        sy = y0 + uy * start
        ex = x0 + ux * end
        ey = y0 + uy * end
        draw.line((sx, sy, ex, ey), fill=fill, width=width)


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    """
    Internal helper to mask boundary.

    Args:
        mask (np.ndarray): Input value for mask.

    Returns:
        np.ndarray: Return value produced by mask boundary.
    """
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask & ~eroded


def _line_width_mm(parsed: ParsedGCode, nozzle_diameter_mm: float) -> float:
    """
    Internal helper to line width mm.

    Args:
        parsed (ParsedGCode): Input value for parsed.
        nozzle_diameter_mm (float): Input value for nozzle diameter mm.

    Returns:
        float: Return value produced by line width mm.
    """
    candidates = []
    for key in ('infill_line_width', 'line_width', 'wall_line_width_x', 'wall_line_width_0'):
        val = parsed.metadata.get(key)
        if isinstance(val, (int, float)) and float(val) > 0:
            candidates.append(float(val))
    if not candidates:
        candidates.append(float(nozzle_diameter_mm))
    return float(min(candidates + [float(nozzle_diameter_mm)]))


def _draw_measurement_frame(preview_img: Image.Image, bbox_xy: Tuple[float, float, float, float], width: int, height: int, padding_px: int = 12):
    """
    Internal helper to draw measurement frame.

    Args:
        preview_img (Image.Image): Input value for preview img.
        bbox_xy (Tuple[float, float, float, float]): Input value for bbox xy.
        width (int): Input value for width.
        height (int): Input value for height.
        padding_px (int): Input value for padding px.

    Returns:
        Any: Return value produced by draw measurement frame.
    """
    draw = ImageDraw.Draw(preview_img)
    font = ImageFont.load_default()
    xmin, xmax, ymin, ymax = bbox_xy
    dx = max(xmax - xmin, 0.0)
    dy = max(ymax - ymin, 0.0)
    frame = (padding_px, padding_px, width - padding_px, height - padding_px)
    draw.rectangle(frame, outline=(180, 180, 180), width=1)
    tick_step = 5.0
    x0, y0, x1, y1 = frame
    _, _, scale = _map_xy_to_pixels(xmin, ymin, bbox_xy, width, height, padding_px)
    for val in np.arange(np.ceil(xmin / tick_step) * tick_step, xmax + 1e-9, tick_step):
        px, _, _ = _map_xy_to_pixels(float(val), ymin, bbox_xy, width, height, padding_px)
        draw.line((px, y1, px, min(height - 1, y1 + 4)), fill=(120, 120, 120), width=1)
        label = f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:.1f}"
        draw.text((px - 8, min(height - 12, y1 + 6)), label, fill=(90, 90, 90), font=font)
    for val in np.arange(np.ceil(ymin / tick_step) * tick_step, ymax + 1e-9, tick_step):
        _, py, _ = _map_xy_to_pixels(xmin, float(val), bbox_xy, width, height, padding_px)
        draw.line((max(0, x0 - 4), py, x0, py), fill=(120, 120, 120), width=1)
        label = f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:.1f}"
        draw.text((1, py - 5), label, fill=(90, 90, 90), font=font)
    draw.text((x0, max(0, y0 - 12)), f"{dx:.1f} mm x {dy:.1f} mm", fill=(70, 70, 70), font=font)
    draw.text((width - 34, height - 12), "mm", fill=(90, 90, 90), font=font)


def render_reference_masks(
    gcode_path: str,
    layers: Iterable[int],
    shape: Tuple[int, int],
    nozzle_diameter_mm: float = 1.0,
    exclude_skirt: bool = True,
    include_types: Optional[Sequence[str]] = None,
    path_window: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """
    Return render reference masks.

    Args:
        gcode_path (str): Input value for gcode path.
        layers (Iterable[int]): Input value for layers.
        shape (Tuple[int, int]): Input value for shape.
        nozzle_diameter_mm (float): Input value for nozzle diameter mm.
        exclude_skirt (bool): Input value for exclude skirt.
        include_types (Optional[Sequence[str]]): Input value for include types.
        path_window (Optional[Tuple[float, float]]): Input value for path window.

    Returns:
        Dict[str, Any]: Return value produced by render reference masks.
    """
    parsed = parse_gcode_segments(
        gcode_path,
        layers=layers,
        exclude_skirt=exclude_skirt,
        include_types=include_types,
        path_window=path_window,
    )
    h, w = int(shape[0]), int(shape[1])
    bbox = parsed.bbox_xy
    per_layer_masks: Dict[int, np.ndarray] = {}
    if parsed.layers:
        first_seg = parsed.segments_by_layer.get(parsed.layers[0], [])
        if first_seg:
            _, _, scale = _map_xy_to_pixels(first_seg[0][0], first_seg[0][1], bbox, w, h)
        else:
            scale = 1.0
    else:
        scale = 1.0
    line_width_mm = _line_width_mm(parsed, nozzle_diameter_mm)
    width_px = max(1, int(round(max(line_width_mm, 0.1) * scale)))
    center_px = 1

    # Transparent overlay for compositing on sample image
    overlay_rgba = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay_rgba)
    # White preview image for setup tab
    preview_img = Image.new('RGB', (w, h), (248, 248, 248))
    preview_draw = ImageDraw.Draw(preview_img)

    # Layer-aware colors: square/base layer in warm orange, top/diagonal layer in cool blue.
    # Keep the width envelope extremely subtle; the centerlines carry the main visual meaning.
    fill_colors = [
        (255, 170, 60, 10),
        (90, 170, 255, 8),
        (255, 170, 60, 10),
        (90, 170, 255, 8),
    ]
    center_colors = [
        (255, 145, 35, 245),
        (65, 150, 255, 245),
        (255, 145, 35, 245),
        (65, 150, 255, 245),
    ]

    for idx, layer in enumerate(parsed.layers):
        img = Image.new('L', (w, h), 0)
        draw = ImageDraw.Draw(img)
        segments = parsed.segments_by_layer.get(layer, [])
        for x0, y0, x1, y1 in segments:
            px0, py0, _ = _map_xy_to_pixels(x0, y0, bbox, w, h)
            px1, py1, _ = _map_xy_to_pixels(x1, y1, bbox, w, h)
            draw.line((px0, py0, px1, py1), fill=255, width=width_px)
            # very light width envelope: good for context, but should not dominate the photo
            overlay_draw.line((px0, py0, px1, py1), fill=fill_colors[idx % len(fill_colors)], width=width_px)
            # explicit expected-path trace for both preview and overlay
            _draw_dotted_line(overlay_draw, (px0, py0), (px1, py1), fill=center_colors[idx % len(center_colors)], width=center_px, dash_px=6.0, gap_px=4.0)
            preview_draw.line((px0, py0, px1, py1), fill=(225, 235, 245), width=width_px)
            _draw_dotted_line(preview_draw, (px0, py0), (px1, py1), fill=center_colors[idx % len(center_colors)][:3], width=center_px, dash_px=6.0, gap_px=4.0)
        layer_mask = np.asarray(img, dtype=np.uint8) > 0
        per_layer_masks[layer] = layer_mask

    combined_mask = np.zeros((h, w), dtype=bool)
    for layer in parsed.layers:
        combined_mask |= per_layer_masks[layer]
    _draw_measurement_frame(preview_img, bbox, w, h)
    return {
        'layers': parsed.layers,
        'per_layer_masks': per_layer_masks,
        'combined_mask': combined_mask,
        'preview_rgb': np.asarray(preview_img, dtype=np.uint8),
        'overlay_rgba': np.asarray(overlay_rgba, dtype=np.uint8),
        'bbox_xy': bbox,
        'scale_px_per_mm': float(scale),
        'available_types': parsed.available_types,
        'filtered_segment_count': parsed.filtered_segment_count,
        'total_segment_count': parsed.total_segment_count,
        'metadata': parsed.metadata,
        'line_width_mm': float(line_width_mm),
        'nominal_size_mm': (float(bbox[1]-bbox[0]), float(bbox[3]-bbox[2])),
    }


def render_reference_preview(
    gcode_path: str,
    layers: Iterable[int],
    nozzle_diameter_mm: float = 1.0,
    exclude_skirt: bool = True,
    size: Tuple[int, int] = (512, 512),
    include_types: Optional[Sequence[str]] = None,
    path_window: Optional[Tuple[float, float]] = None,
) -> Image.Image:
    """
    Return render reference preview.

    Args:
        gcode_path (str): Input value for gcode path.
        layers (Iterable[int]): Input value for layers.
        nozzle_diameter_mm (float): Input value for nozzle diameter mm.
        exclude_skirt (bool): Input value for exclude skirt.
        size (Tuple[int, int]): Input value for size.
        include_types (Optional[Sequence[str]]): Input value for include types.
        path_window (Optional[Tuple[float, float]]): Input value for path window.

    Returns:
        Image.Image: Return value produced by render reference preview.
    """
    rendered = render_reference_masks(
        gcode_path=gcode_path,
        layers=layers,
        shape=(int(size[1]), int(size[0])),
        nozzle_diameter_mm=nozzle_diameter_mm,
        exclude_skirt=exclude_skirt,
        include_types=include_types,
        path_window=path_window,
    )
    return Image.fromarray(rendered['preview_rgb'], mode='RGB')
