from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_erosion
from skimage.morphology import skeletonize

from core.domain.experiment_record import ExperimentRecord
from core.reference.gcode_reference import render_reference_masks


@dataclass
class ImageProcessingResult:
    """
    Container for image processing result data.
    """
    image_path: str
    contrasted_grayscale_path: Optional[str]
    mask_path: Optional[str]
    outputs: Dict[str, float]
    metadata: Dict[str, Any]


def _safe_stem(path: Path) -> str:
    """
    Internal helper to safe stem.

    Args:
        path (Path): Input value for path.

    Returns:
        str: Return value produced by safe stem.
    """
    return path.stem.replace(' ', '_').replace(':', '_')


def _to_rgb_array(image: Image.Image) -> np.ndarray:
    """
    Internal helper to to rgb array.

    Args:
        image (Image.Image): Input value for image.

    Returns:
        np.ndarray: Return value produced by to rgb array.
    """
    return np.asarray(image.convert('RGB'), dtype=np.uint8)


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """
    Internal helper to normalize to uint8.

    Args:
        arr (np.ndarray): Input value for arr.

    Returns:
        np.ndarray: Return value produced by normalize to uint8.
    """
    arr = np.asarray(arr, dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros((1, 1), dtype=np.uint8)
    lo = float(np.min(arr[finite]))
    hi = float(np.max(arr[finite]))
    if hi <= lo:
        return np.zeros(arr.shape[:2], dtype=np.uint8)
    norm = (arr - lo) / (hi - lo)
    return np.clip(255.0 * norm, 0.0, 255.0).astype(np.uint8)


def _auto_contrast(gray: np.ndarray, lower_pct: float = 1.0, upper_pct: float = 99.0) -> np.ndarray:
    """
    Internal helper to auto contrast.

    Args:
        gray (np.ndarray): Input value for gray.
        lower_pct (float): Input value for lower pct.
        upper_pct (float): Input value for upper pct.

    Returns:
        np.ndarray: Return value produced by auto contrast.
    """
    flat = gray.reshape(-1).astype(np.float32)
    lo = np.percentile(flat, lower_pct)
    hi = np.percentile(flat, upper_pct)
    if hi <= lo:
        return gray.copy()
    stretched = (gray.astype(np.float32) - lo) / (hi - lo)
    stretched = np.clip(stretched, 0.0, 1.0)
    return (255.0 * stretched).astype(np.uint8)


def _otsu_threshold(gray: np.ndarray) -> int:
    """
    Internal helper to otsu threshold.

    Args:
        gray (np.ndarray): Input value for gray.

    Returns:
        int: Return value produced by otsu threshold.
    """
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 128
    sum_total = np.dot(np.arange(256, dtype=np.float64), hist)
    sum_back = 0.0
    weight_back = 0.0
    max_var = -1.0
    threshold = 128
    for t in range(256):
        weight_back += hist[t]
        if weight_back <= 0:
            continue
        weight_fore = total - weight_back
        if weight_fore <= 0:
            break
        sum_back += t * hist[t]
        mean_back = sum_back / weight_back
        mean_fore = (sum_total - sum_back) / weight_fore
        between = weight_back * weight_fore * (mean_back - mean_fore) ** 2
        if between > max_var:
            max_var = between
            threshold = t
    return int(threshold)


def _mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    """
    Internal helper to mask to uint8.

    Args:
        mask (np.ndarray): Input value for mask.

    Returns:
        np.ndarray: Return value produced by mask to uint8.
    """
    return np.asarray(mask, dtype=np.uint8) * 255


def _morph(mask: np.ndarray, operation: str, size: int = 5) -> np.ndarray:
    """
    Internal helper to morph.

    Args:
        mask (np.ndarray): Input value for mask.
        operation (str): Input value for operation.
        size (int): Input value for size.

    Returns:
        np.ndarray: Return value produced by morph.
    """
    image = Image.fromarray(_mask_to_uint8(mask), mode='L')
    if operation == 'dilate':
        image = image.filter(ImageFilter.MaxFilter(size=size))
    elif operation == 'erode':
        image = image.filter(ImageFilter.MinFilter(size=size))
    else:
        raise ValueError(f'Unsupported morph operation: {operation}')
    return np.asarray(image, dtype=np.uint8) > 127


def _open_close(mask: np.ndarray, open_size: int = 3, close_size: int = 5) -> np.ndarray:
    """
    Internal helper to open close.

    Args:
        mask (np.ndarray): Input value for mask.
        open_size (int): Input value for open size.
        close_size (int): Input value for close size.

    Returns:
        np.ndarray: Return value produced by open close.
    """
    mask = _morph(mask, 'erode', size=open_size)
    mask = _morph(mask, 'dilate', size=open_size)
    mask = _morph(mask, 'dilate', size=close_size)
    mask = _morph(mask, 'erode', size=close_size)
    return mask


def _connected_components(mask: np.ndarray):
    """
    Internal helper to connected components.

    Args:
        mask (np.ndarray): Input value for mask.

    Returns:
        Any: Return value produced by connected components.
    """
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    components = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            coords = []
            while stack:
                cy, cx = stack.pop()
                coords.append((cy, cx))
                for ny in range(max(0, cy - 1), min(h, cy + 2)):
                    for nx in range(max(0, cx - 1), min(w, cx + 2)):
                        if mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
            components.append(coords)
    return components


def _select_main_component(mask: np.ndarray) -> np.ndarray:
    """
    Internal helper to select main component.

    Args:
        mask (np.ndarray): Input value for mask.

    Returns:
        np.ndarray: Return value produced by select main component.
    """
    comps = _connected_components(mask)
    if not comps:
        return np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    cy = 0.5 * (h - 1)
    cx = 0.5 * (w - 1)
    best_score = None
    best = None
    for coords in comps:
        ys = np.array([p[0] for p in coords], dtype=float)
        xs = np.array([p[1] for p in coords], dtype=float)
        area = float(len(coords))
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()
        centroid_dist = ((ys.mean() - cy) / max(h, 1)) ** 2 + ((xs.mean() - cx) / max(w, 1)) ** 2
        compactness_bonus = ((y1 - y0 + 1.0) * (x1 - x0 + 1.0)) / max(area, 1.0)
        score = area - 0.15 * area * centroid_dist - 0.05 * compactness_bonus
        if best_score is None or score > best_score:
            best_score = score
            best = coords
    cleaned = np.zeros_like(mask, dtype=bool)
    for y, x in best:
        cleaned[y, x] = True
    return cleaned


def _bbox_from_mask(mask: np.ndarray, padding_ratio: float = 0.06) -> Tuple[int, int, int, int]:
    """
    Internal helper to bbox from mask.

    Args:
        mask (np.ndarray): Input value for mask.
        padding_ratio (float): Input value for padding ratio.

    Returns:
        Tuple[int, int, int, int]: Return value produced by bbox from mask.
    """
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        h, w = mask.shape
        return 0, h, 0, w
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h, w = mask.shape
    pad_y = max(4, int((y1 - y0 + 1) * padding_ratio))
    pad_x = max(4, int((x1 - x0 + 1) * padding_ratio))
    return max(0, y0 - pad_y), min(h, y1 + pad_y + 1), max(0, x0 - pad_x), min(w, x1 + pad_x + 1)




def _center_and_size_from_mask(mask: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Internal helper to center and size from mask.

    Args:
        mask (np.ndarray): Input value for mask.

    Returns:
        Tuple[float, float, float, float]: Return value produced by center and size from mask.
    """
    ys, xs = np.where(mask)
    h, w = mask.shape
    if ys.size == 0 or xs.size == 0:
        return 0.5 * (h - 1), 0.5 * (w - 1), float(h), float(w)
    cy = float(np.mean(ys))
    cx = float(np.mean(xs))
    bh = float(ys.max() - ys.min() + 1)
    bw = float(xs.max() - xs.min() + 1)
    return cy, cx, bh, bw


def _transform_mask_centered(mask: np.ndarray, scale: float, tx: float, ty: float, output_shape: Tuple[int, int]) -> np.ndarray:
    """
    Internal helper to transform mask centered.

    Args:
        mask (np.ndarray): Input value for mask.
        scale (float): Input value for scale.
        tx (float): Input value for tx.
        ty (float): Input value for ty.
        output_shape (Tuple[int, int]): Input value for output shape.

    Returns:
        np.ndarray: Return value produced by transform mask centered.
    """
    out_h, out_w = int(output_shape[0]), int(output_shape[1])
    if out_h <= 0 or out_w <= 0:
        return np.zeros((1, 1), dtype=bool)
    src = (np.asarray(mask, dtype=np.uint8) * 255)
    img = Image.fromarray(src, mode='L')
    new_w = max(1, int(round(img.width * max(scale, 1e-3))))
    new_h = max(1, int(round(img.height * max(scale, 1e-3))))
    resized = img.resize((new_w, new_h), resample=Image.Resampling.NEAREST)
    canvas = Image.new('L', (out_w, out_h), 0)
    left = int(round((out_w - new_w) / 2.0 + tx))
    top = int(round((out_h - new_h) / 2.0 + ty))
    paste_x0 = max(0, left)
    paste_y0 = max(0, top)
    paste_x1 = min(out_w, left + new_w)
    paste_y1 = min(out_h, top + new_h)
    if paste_x1 <= paste_x0 or paste_y1 <= paste_y0:
        return np.zeros((out_h, out_w), dtype=bool)
    crop_x0 = max(0, -left)
    crop_y0 = max(0, -top)
    crop_x1 = crop_x0 + (paste_x1 - paste_x0)
    crop_y1 = crop_y0 + (paste_y1 - paste_y0)
    crop = resized.crop((crop_x0, crop_y0, crop_x1, crop_y1))
    canvas.paste(crop, (paste_x0, paste_y0))
    return np.asarray(canvas, dtype=np.uint8) > 127


def _transform_rgba_centered(rgba: np.ndarray, scale: float, tx: float, ty: float, output_shape: Tuple[int, int]) -> np.ndarray:
    """
    Internal helper to transform rgba centered.

    Args:
        rgba (np.ndarray): Input value for rgba.
        scale (float): Input value for scale.
        tx (float): Input value for tx.
        ty (float): Input value for ty.
        output_shape (Tuple[int, int]): Input value for output shape.

    Returns:
        np.ndarray: Return value produced by transform rgba centered.
    """
    out_h, out_w = int(output_shape[0]), int(output_shape[1])
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        return np.zeros((out_h, out_w, 4), dtype=np.uint8)
    img = Image.fromarray(arr, mode='RGBA')
    new_w = max(1, int(round(img.width * max(scale, 1e-3))))
    new_h = max(1, int(round(img.height * max(scale, 1e-3))))
    resized = img.resize((new_w, new_h), resample=Image.Resampling.NEAREST)
    canvas = Image.new('RGBA', (out_w, out_h), (0, 0, 0, 0))
    left = int(round((out_w - new_w) / 2.0 + tx))
    top = int(round((out_h - new_h) / 2.0 + ty))
    paste_x0 = max(0, left)
    paste_y0 = max(0, top)
    paste_x1 = min(out_w, left + new_w)
    paste_y1 = min(out_h, top + new_h)
    if paste_x1 <= paste_x0 or paste_y1 <= paste_y0:
        return np.zeros((out_h, out_w, 4), dtype=np.uint8)
    crop_x0 = max(0, -left)
    crop_y0 = max(0, -top)
    crop_x1 = crop_x0 + (paste_x1 - paste_x0)
    crop_y1 = crop_y0 + (paste_y1 - paste_y0)
    crop = resized.crop((crop_x0, crop_y0, crop_x1, crop_y1))
    canvas.paste(crop, (paste_x0, paste_y0), crop)
    return np.asarray(canvas, dtype=np.uint8)


def _resize_bool(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """
    Internal helper to resize bool.

    Args:
        mask (np.ndarray): Input value for mask.
        shape (Tuple[int, int]): Input value for shape.

    Returns:
        np.ndarray: Return value produced by resize bool.
    """
    h, w = int(shape[0]), int(shape[1])
    img = Image.fromarray((np.asarray(mask, dtype=np.uint8) * 255), mode='L')
    resized = img.resize((max(1, w), max(1, h)), resample=Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8) > 127


def _crop_array(arr: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Internal helper to crop array.

    Args:
        arr (np.ndarray): Input value for arr.
        bbox (Tuple[int, int, int, int]): Input value for bbox.

    Returns:
        np.ndarray: Return value produced by crop array.
    """
    y0, y1, x0, x1 = [int(v) for v in bbox]
    if arr.ndim == 2:
        return arr[y0:y1, x0:x1]
    return arr[y0:y1, x0:x1, ...]


def _compose_square_crop_bbox(square_mask: np.ndarray, shape: Tuple[int, int], pad_ratio: float = 0.18) -> Tuple[int, int, int, int]:
    """
    Internal helper to compose square crop bbox.

    Args:
        square_mask (np.ndarray): Input value for square mask.
        shape (Tuple[int, int]): Input value for shape.
        pad_ratio (float): Input value for pad ratio.

    Returns:
        Tuple[int, int, int, int]: Return value produced by compose square crop bbox.
    """
    y0, y1, x0, x1 = _bbox_from_mask(square_mask, padding_ratio=pad_ratio)
    h, w = shape
    return max(0, y0), min(h, y1), max(0, x0), min(w, x1)


def _dice_score(a: np.ndarray, b: np.ndarray) -> float:
    """
    Internal helper to dice score.

    Args:
        a (np.ndarray): Input value for a.
        b (np.ndarray): Input value for b.

    Returns:
        float: Return value produced by dice score.
    """
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    denom = float(np.count_nonzero(a) + np.count_nonzero(b))
    if denom <= 0:
        return 0.0
    inter = float(np.count_nonzero(a & b))
    return float((2.0 * inter) / denom)


def _register_reference_to_mask(
    observed_mask: np.ndarray,
    ref_masks_by_name: Mapping[str, np.ndarray],
    ref_overlay_rgba: Optional[np.ndarray] = None,
    anchor_name: str = 'square',
    coarse_max_dim: int = 220,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray], Dict[str, float]]:
    """
    Internal helper to register reference to mask.

    Args:
        observed_mask (np.ndarray): Input value for observed mask.
        ref_masks_by_name (Mapping[str, np.ndarray]): Input value for ref masks by name.
        ref_overlay_rgba (Optional[np.ndarray]): Input value for ref overlay rgba.
        anchor_name (str): Input value for anchor name.
        coarse_max_dim (int): Input value for coarse max dim.

    Returns:
        Tuple[Dict[str, np.ndarray], Optional[np.ndarray], Dict[str, float]]: Return value produced by register reference to mask.
    """
    if not ref_masks_by_name:
        return {}, ref_overlay_rgba, {'scale': 1.0, 'tx': 0.0, 'ty': 0.0, 'score': 0.0}
    shape = observed_mask.shape
    combined = np.zeros(shape, dtype=bool)
    for m in ref_masks_by_name.values():
        combined |= np.asarray(m, dtype=bool)
    anchor = np.asarray(ref_masks_by_name.get(anchor_name, combined), dtype=bool)
    if not np.any(combined) or not np.any(observed_mask):
        return {k: np.asarray(v, dtype=bool) for k, v in ref_masks_by_name.items()}, ref_overlay_rgba, {'scale': 1.0, 'tx': 0.0, 'ty': 0.0, 'score': 0.0}

    obs_cy, obs_cx, obs_h, obs_w = _center_and_size_from_mask(observed_mask)
    ref_cy, ref_cx, ref_h, ref_w = _center_and_size_from_mask(anchor if np.any(anchor) else combined)
    frame_cy = 0.5 * (shape[0] - 1)
    frame_cx = 0.5 * (shape[1] - 1)
    init_scale = float(np.clip(0.5 * (obs_h / max(ref_h, 1.0) + obs_w / max(ref_w, 1.0)), 0.55, 1.75))
    scaled_ref_cy = frame_cy + init_scale * (ref_cy - frame_cy)
    scaled_ref_cx = frame_cx + init_scale * (ref_cx - frame_cx)
    init_ty = float(obs_cy - scaled_ref_cy)
    init_tx = float(obs_cx - scaled_ref_cx)

    max_dim = max(shape)
    if max_dim > coarse_max_dim:
        factor = coarse_max_dim / float(max_dim)
        coarse_shape = (max(32, int(round(shape[0] * factor))), max(32, int(round(shape[1] * factor))))
    else:
        factor = 1.0
        coarse_shape = shape

    obs_eval = _morph(observed_mask, 'dilate', size=9)
    obs_eval_small = _resize_bool(obs_eval, coarse_shape)
    anchor_small = _resize_bool(anchor if np.any(anchor) else combined, coarse_shape)

    base_scale = init_scale
    base_tx = init_tx * factor
    base_ty = init_ty * factor
    shift_px = max(2.0, 0.03 * max(coarse_shape))
    scale_grid = [base_scale * s for s in (0.90, 0.96, 1.0, 1.04, 1.10)]
    tx_grid = [base_tx + d for d in (-2*shift_px, -shift_px, 0.0, shift_px, 2*shift_px)]
    ty_grid = [base_ty + d for d in (-2*shift_px, -shift_px, 0.0, shift_px, 2*shift_px)]

    best_score = None
    best_params_small = (base_scale, base_tx, base_ty)
    for scale in scale_grid:
        for tx in tx_grid:
            for ty in ty_grid:
                candidate_small = _transform_mask_centered(anchor_small, scale, tx, ty, coarse_shape)
                score = _dice_score(obs_eval_small, _morph(candidate_small, 'dilate', size=7))
                if best_score is None or score > best_score:
                    best_score = score
                    best_params_small = (float(scale), float(tx), float(ty))

    scale = float(best_params_small[0])
    tx = float(best_params_small[1] / factor)
    ty = float(best_params_small[2] / factor)
    transformed_masks = {k: _transform_mask_centered(np.asarray(v, dtype=bool), scale, tx, ty, shape) for k, v in ref_masks_by_name.items()}
    transformed_overlay = None if ref_overlay_rgba is None else _transform_rgba_centered(ref_overlay_rgba, scale, tx, ty, shape)
    return transformed_masks, transformed_overlay, {'scale': float(scale), 'tx': float(tx), 'ty': float(ty), 'score': float(best_score or 0.0)}


def _slurry_score(rgb: np.ndarray) -> np.ndarray:
    """
    Internal helper to slurry score.

    Args:
        rgb (np.ndarray): Input value for rgb.

    Returns:
        np.ndarray: Return value produced by slurry score.
    """
    rgb = rgb.astype(np.float32)
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    warmth = (r + 0.65 * g) - 1.25 * b
    saturation = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    return 0.75 * warmth + 0.25 * saturation


def _segment_slurry(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Internal helper to segment slurry.

    Args:
        rgb (np.ndarray): Input value for rgb.

    Returns:
        Tuple[np.ndarray, np.ndarray, int]: Return value produced by segment slurry.
    """
    score = _slurry_score(rgb)
    score_uint8 = _auto_contrast(_normalize_to_uint8(score))
    threshold = _otsu_threshold(score_uint8)
    mask = score_uint8 > threshold
    fg_fraction = float(np.count_nonzero(mask) / mask.size) if mask.size else 0.0
    if fg_fraction < 0.002 or fg_fraction > 0.80:
        alt = score_uint8 < threshold
        alt_fraction = float(np.count_nonzero(alt) / alt.size) if alt.size else 0.0
        if 0.002 <= alt_fraction <= 0.80:
            mask = alt
    mask = _open_close(mask, open_size=3, close_size=5)
    return mask, score_uint8, int(threshold)


def _signed_distance_square(shape: Tuple[int, int], power: float = 8.0) -> np.ndarray:
    """
    Internal helper to signed distance square.

    Args:
        shape (Tuple[int, int]): Input value for shape.
        power (float): Input value for power.

    Returns:
        np.ndarray: Return value produced by signed distance square.
    """
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    x = 2.0 * (xx / max(w - 1, 1)) - 1.0
    y = 2.0 * (yy / max(h - 1, 1)) - 1.0
    rho = (np.abs(x) ** power + np.abs(y) ** power) ** (1.0 / power)
    return rho


def _make_square_template(shape: Tuple[int, int]) -> np.ndarray:
    """
    Internal helper to make square template.

    Args:
        shape (Tuple[int, int]): Input value for shape.

    Returns:
        np.ndarray: Return value produced by make square template.
    """
    rho = _signed_distance_square(shape, power=8.0)
    levels = [0.88, 0.68, 0.48, 0.28]
    band = 0.055
    mask = np.zeros(shape, dtype=bool)
    for level in levels:
        mask |= np.abs(rho - level) <= band
    return mask


def _make_diagonal_template(shape: Tuple[int, int], angle_deg: float = 45.0) -> np.ndarray:
    """
    Internal helper to make diagonal template.

    Args:
        shape (Tuple[int, int]): Input value for shape.
        angle_deg (float): Input value for angle deg.

    Returns:
        np.ndarray: Return value produced by make diagonal template.
    """
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    x = 2.0 * (xx / max(w - 1, 1)) - 1.0
    y = 2.0 * (yy / max(h - 1, 1)) - 1.0
    theta = np.deg2rad(angle_deg)
    u = np.cos(theta) * x + np.sin(theta) * y
    rho = _signed_distance_square(shape, power=8.0)
    spacing = 0.22
    half_width = 0.05
    mask = np.zeros(shape, dtype=bool)
    for offset in np.arange(-1.20, 1.21, spacing):
        mask |= np.abs(u - offset) <= half_width
    mask &= rho <= 0.86
    return mask


def _template_coverage(mask: np.ndarray, template: np.ndarray) -> float:
    """
    Internal helper to template coverage.

    Args:
        mask (np.ndarray): Input value for mask.
        template (np.ndarray): Input value for template.

    Returns:
        float: Return value produced by template coverage.
    """
    denom = float(np.count_nonzero(template))
    if denom <= 0:
        return 0.0
    return float(np.count_nonzero(mask & template) / denom)


def _largest_component_ratio(mask: np.ndarray) -> float:
    """
    Internal helper to largest component ratio.

    Args:
        mask (np.ndarray): Input value for mask.

    Returns:
        float: Return value produced by largest component ratio.
    """
    comps = _connected_components(mask)
    total = int(np.count_nonzero(mask))
    if total <= 0 or not comps:
        return 0.0
    best = max(len(c) for c in comps)
    return float(best / total)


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


def _dotted_from_mask(mask: np.ndarray, period: int = 8) -> np.ndarray:
    """
    Internal helper to dotted from mask.

    Args:
        mask (np.ndarray): Input value for mask.
        period (int): Input value for period.

    Returns:
        np.ndarray: Return value produced by dotted from mask.
    """
    yy, xx = np.indices(mask.shape)
    pattern = ((xx + yy) % period) < max(2, period // 2)
    return mask & pattern


def _alpha_composite(base_rgb: np.ndarray, overlay_rgba: np.ndarray) -> np.ndarray:
    """
    Internal helper to alpha composite.

    Args:
        base_rgb (np.ndarray): Input value for base rgb.
        overlay_rgba (np.ndarray): Input value for overlay rgba.

    Returns:
        np.ndarray: Return value produced by alpha composite.
    """
    base = base_rgb.astype(np.float32)
    over = overlay_rgba[:, :, :3].astype(np.float32)
    alpha = overlay_rgba[:, :, 3:4].astype(np.float32) / 255.0
    out = over * alpha + base * (1.0 - alpha)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _build_debug_overlay(
    rgb: np.ndarray,
    mask: np.ndarray,
    active_template: np.ndarray,
    reference_overlay_rgba: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Internal helper to build debug overlay.

    Args:
        rgb (np.ndarray): Input value for rgb.
        mask (np.ndarray): Input value for mask.
        active_template (np.ndarray): Input value for active template.
        reference_overlay_rgba (Optional[np.ndarray]): Input value for reference overlay rgba.

    Returns:
        np.ndarray: Return value produced by build debug overlay.
    """
    h, w = mask.shape
    overlay_rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # Use the registered G-code overlay directly as the intended-path layer.
    # It already contains a faint width envelope and dotted centerlines, which is
    # visually cleaner than re-skeletonizing the full active template here.
    if reference_overlay_rgba is not None and reference_overlay_rgba.shape[:2] == mask.shape:
        ref = reference_overlay_rgba.astype(np.uint8).copy()
        # Keep width envelopes subtle but preserve the intended-path trace.
        ref_alpha = ref[:, :, 3].astype(np.float32)
        strong = ref_alpha >= 180  # dotted expected-path trace
        weak = ~strong             # width envelope / other low-alpha hints
        new_alpha = ref_alpha.copy()
        new_alpha[weak] = np.clip(new_alpha[weak] * 0.45, 0, 255)
        new_alpha[strong] = np.clip(new_alpha[strong] * 0.95, 0, 255)
        ref[:, :, 3] = new_alpha.astype(np.uint8)
        overlay_rgba = np.maximum(overlay_rgba, ref)

    observed_boundary = _mask_boundary(mask)
    observed_skeleton = skeletonize(mask)
    observed_skeleton_dotted = _dotted_from_mask(observed_skeleton, period=8)

    # Draw the observed print as contour-first, centerline-second.
    # This is meant to behave like a debug drawing, not a filled segmentation mask.
    overlay_rgba[observed_boundary] = np.array([70, 255, 80, 220], dtype=np.uint8)
    overlay_rgba[observed_skeleton_dotted] = np.array([250, 250, 250, 235], dtype=np.uint8)

    return _alpha_composite(rgb, overlay_rgba)


def process_image(
    image_path: str,
    artifact_dir: Optional[str] = None,
    save_mask: bool = True,
    experiment_type: str = 'two_layer',
    reference_spec: Optional[Dict[str, Any]] = None,
) -> ImageProcessingResult:
    """
    Return process image.

    Args:
        image_path (str): Input value for image path.
        artifact_dir (Optional[str]): Input value for artifact dir.
        save_mask (bool): Input value for save mask.
        experiment_type (str): Input value for experiment type.
        reference_spec (Optional[Dict[str, Any]]): Input value for reference spec.

    Returns:
        ImageProcessingResult: Return value produced by process image.
    """
    src_path = Path(image_path)
    with Image.open(src_path) as img:
        rgb_full = _to_rgb_array(img)

    coarse_mask, coarse_score, coarse_threshold = _segment_slurry(rgb_full)
    main_component = _select_main_component(coarse_mask)
    y0, y1, x0, x1 = _bbox_from_mask(main_component)

    rgb = rgb_full[y0:y1, x0:x1]
    mask, score_uint8, threshold = _segment_slurry(rgb)
    mask = _select_main_component(mask)
    if np.count_nonzero(mask) == 0:
        mask = _segment_slurry(rgb)[0]

    reference_preview = None
    reference_overlay_rgba = None
    reference_metadata: Dict[str, Any] = {}
    used_gcode_reference = False
    registration_info: Dict[str, float] = {}
    square_template = _make_square_template(mask.shape)
    diagonal_template = _make_diagonal_template(mask.shape, angle_deg=45.0)
    active_template = square_template if experiment_type == 'single_layer' else (square_template | diagonal_template)
    square_anchor_crop_applied = False
    if reference_spec and reference_spec.get('gcode_path'):
        try:
            rendered = render_reference_masks(
                gcode_path=str(reference_spec['gcode_path']),
                layers=reference_spec.get('selected_layers') or [],
                shape=mask.shape,
                nozzle_diameter_mm=float(reference_spec.get('nozzle_diameter_mm', 1.0)),
                exclude_skirt=bool(reference_spec.get('exclude_skirt', True)),
                include_types=reference_spec.get('selected_types'),
                path_window=tuple(reference_spec.get('path_window', (0.0, 1.0))),
            )
            ref_layers = rendered.get('layers', [])
            per_layer = rendered.get('per_layer_masks', {})
            if ref_layers:
                raw_square = np.asarray(per_layer.get(ref_layers[0], square_template), dtype=bool)
                raw_diagonal = np.asarray(per_layer.get(ref_layers[1], diagonal_template), dtype=bool) if len(ref_layers) >= 2 else np.zeros_like(raw_square, dtype=bool)
                raw_active = np.asarray(rendered.get('combined_mask', raw_square | raw_diagonal), dtype=bool)
                transformed_masks, transformed_overlay, registration_info = _register_reference_to_mask(
                    mask,
                    {'square': raw_square, 'diagonal': raw_diagonal, 'active': raw_active},
                    ref_overlay_rgba=rendered.get('overlay_rgba'),
                    anchor_name='square',
                )
                square_template = transformed_masks.get('square', raw_square)
                diagonal_template = transformed_masks.get('diagonal', raw_diagonal)
                active_template = transformed_masks.get('active', raw_active)
                reference_overlay_rgba = transformed_overlay
                # Use registered square patch as the final crop anchor so alignment drives cropping
                if np.any(square_template):
                    crop_bbox = _compose_square_crop_bbox(square_template, mask.shape, pad_ratio=0.22)
                    rgb = _crop_array(rgb, crop_bbox)
                    score_uint8 = _crop_array(score_uint8, crop_bbox)
                    mask = _crop_array(mask, crop_bbox)
                    square_template = _crop_array(square_template, crop_bbox)
                    diagonal_template = _crop_array(diagonal_template, crop_bbox)
                    active_template = _crop_array(active_template, crop_bbox)
                    if reference_overlay_rgba is not None:
                        reference_overlay_rgba = _crop_array(reference_overlay_rgba, crop_bbox)
                    square_anchor_crop_applied = True
                # Prepare a compact preview using the already rendered reference image and the same crop when possible
                reference_preview = rendered.get('preview_rgb')
                if reference_preview is not None and square_anchor_crop_applied:
                    reference_preview = _crop_array(reference_preview, crop_bbox)
                reference_metadata = {
                    'reference_mode': 'gcode',
                    'gcode_path': str(reference_spec['gcode_path']),
                    'selected_layers': [int(v) for v in ref_layers],
                    'selected_types': [str(v) for v in (reference_spec.get('selected_types') or [])],
                    'exclude_skirt': bool(reference_spec.get('exclude_skirt', True)),
                    'nozzle_diameter_mm': float(reference_spec.get('nozzle_diameter_mm', 1.0)),
                    'path_window': [float(v) for v in reference_spec.get('path_window', (0.0, 1.0))],
                    'gcode_bbox_xy': [float(v) for v in rendered.get('bbox_xy', (0, 0, 0, 0))],
                    'gcode_scale_px_per_mm': float(rendered.get('scale_px_per_mm', 1.0)),
                    'filtered_segment_count': int(rendered.get('filtered_segment_count', 0)),
                    'total_segment_count': int(rendered.get('total_segment_count', 0)),
                    'registration': registration_info,
                    'square_anchor_crop_applied': bool(square_anchor_crop_applied),
                }
                used_gcode_reference = True
            else:
                reference_metadata = {'reference_mode': 'template_fallback', 'reference_error': 'No printable layers found in selected G-code filters.'}
        except Exception as exc:
            reference_metadata = {'reference_mode': 'template_fallback', 'reference_error': str(exc)}

    active_template_dilated = _morph(active_template, 'dilate', size=7)

    material_pixels = float(np.count_nonzero(mask))
    union_pixels = float(np.count_nonzero(active_template))
    in_template_pixels = float(np.count_nonzero(mask & active_template_dilated))
    outside_pixels = float(np.count_nonzero(mask & ~active_template_dilated))

    square_coverage = _template_coverage(mask, square_template)
    diagonal_coverage = _template_coverage(mask, diagonal_template) if experiment_type != 'single_layer' else 0.0
    overspill_ratio = float(outside_pixels / max(material_pixels, 1.0))
    continuity_score = _largest_component_ratio(mask & active_template_dilated)
    print_area_ratio = float(material_pixels / max(mask.size, 1))
    layer_balance = float(1.0 - abs(square_coverage - diagonal_coverage)) if experiment_type != 'single_layer' else float(square_coverage)
    template_fill_ratio = float(in_template_pixels / max(union_pixels, 1.0))

    outputs = {
        'square_coverage': float(square_coverage),
        'diagonal_coverage': float(diagonal_coverage),
        'overspill_ratio': float(overspill_ratio),
        'continuity_score': float(continuity_score),
        'print_area_ratio': float(print_area_ratio),
        'layer_balance': float(layer_balance),
        'template_fill_ratio': float(template_fill_ratio),
    }

    overlay = _build_debug_overlay(rgb, mask, active_template, reference_overlay_rgba=reference_overlay_rgba)
    metadata: Dict[str, Any] = {
        'experiment_type': experiment_type,
        'image_processor': {
            'threshold': int(threshold),
            'coarse_threshold': int(coarse_threshold),
            'image_shape': [int(v) for v in rgb_full.shape[:2]],
            'roi_bbox_yxyx': [int(y0), int(y1), int(x0), int(x1)],
            'roi_shape': [int(v) for v in rgb.shape[:2]],
            'foreground_fraction': float(material_pixels / max(mask.size, 1)),
            'active_template_fraction': float(np.count_nonzero(active_template) / max(active_template.size, 1)),
            'template_kind': 'gcode_reference' if used_gcode_reference else ('square_only' if experiment_type == 'single_layer' else 'square_plus_diagonal'),
            'square_anchor_crop_applied': bool(square_anchor_crop_applied),
        }
    }
    if registration_info:
        metadata['image_processor']['reference_registration'] = registration_info
    if reference_metadata:
        metadata['reference'] = reference_metadata

    contrasted_path = None
    mask_path = None
    if artifact_dir is not None:
        artifact_root = Path(artifact_dir)
        artifact_root.mkdir(parents=True, exist_ok=True)
        stem = _safe_stem(src_path)
        contrasted_path = str(artifact_root / f'{stem}_score_roi.png')
        roi_path = str(artifact_root / f'{stem}_roi.png')
        overlay_path = str(artifact_root / f'{stem}_overlay.png')
        Image.fromarray(score_uint8, mode='L').save(contrasted_path)
        Image.fromarray(rgb, mode='RGB').save(roi_path)
        Image.fromarray(overlay, mode='RGB').save(overlay_path)
        metadata['roi_path'] = roi_path
        metadata['overlay_path'] = overlay_path
        if reference_preview is not None:
            reference_preview_path = str(artifact_root / f'{stem}_reference_preview.png')
            Image.fromarray(reference_preview, mode='RGB').save(reference_preview_path)
            metadata['reference_preview_path'] = reference_preview_path
        if save_mask:
            mask_path = str(artifact_root / f'{stem}_mask.png')
            Image.fromarray(_mask_to_uint8(mask), mode='L').save(mask_path)

    return ImageProcessingResult(
        image_path=str(src_path),
        contrasted_grayscale_path=contrasted_path,
        mask_path=mask_path,
        outputs=outputs,
        metadata=metadata,
    )


def record_from_image(
    image_path: str,
    inputs: Dict[str, float],
    experiment_type: str,
    artifact_dir: Optional[str] = None,
    notes: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    reference_spec: Optional[Dict[str, Any]] = None,
) -> ExperimentRecord:
    """
    Return record from image.

    Args:
        image_path (str): Input value for image path.
        inputs (Dict[str, float]): Input value for inputs.
        experiment_type (str): Input value for experiment type.
        artifact_dir (Optional[str]): Input value for artifact dir.
        notes (Optional[str]): Input value for notes.
        metadata (Optional[Dict[str, Any]]): Input value for metadata.
        reference_spec (Optional[Dict[str, Any]]): Input value for reference spec.

    Returns:
        ExperimentRecord: Return value produced by record from image.
    """
    result = process_image(
        image_path=image_path,
        artifact_dir=artifact_dir,
        experiment_type=experiment_type,
        reference_spec=reference_spec,
    )
    merged_metadata: Dict[str, Any] = dict(metadata or {})
    merged_metadata.update(result.metadata)
    if result.contrasted_grayscale_path is not None:
        merged_metadata['contrasted_grayscale_path'] = result.contrasted_grayscale_path
    if result.mask_path is not None:
        merged_metadata['mask_path'] = result.mask_path
    merged_metadata['experiment_type'] = experiment_type
    return ExperimentRecord(
        inputs={k: float(v) for k, v in inputs.items()},
        outputs=result.outputs,
        image_path=result.image_path,
        notes=notes,
        metadata=merged_metadata,
        experiment_type=experiment_type,
    )
