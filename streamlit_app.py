from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from configs.ceramic_tracks import make_config_for_track, with_runtime_choices
from core.analysis.model_slice_plot import (
    build_model_slice_plot,
    build_one_input_many_outputs_plot,
    build_one_output_many_inputs_plot,
    default_fixed_inputs,
    supported_input_range,
)
from core.analysis.relevance import (
    build_input_relevance_bars,
    build_output_relevance_bars,
    build_relevance_heatmap,
    compute_relevance_matrix,
)
from core.analysis.interpretation import (
    effect_strength_label,
    effect_strength_message,
    recommendation_message,
    recommendation_mode_label,
    support_level_label,
    support_level_message,
    summarize_metric,
)
from core.datasets.dataset_builder import build_dataset, filter_complete_records
from core.orchestration.ae_loop import _build_model
from core.orchestration.app_service import BackendService
from core.parsing.sample_naming import FilenameParseError, parse_inputs_from_filename
from core.reference.gcode_reference import parse_gcode_segments, render_reference_preview

APP_ROOT = Path(__file__).resolve().parent
DEFAULT_STORE = str(APP_ROOT / "data" / "experiments.json")
DEFAULT_ARTIFACTS = str(APP_ROOT / "artifacts")
TRACK_LABELS = {
    "single_layer": "Single-layer tuning",
    "two_layer": "Two-layer tuning",
}
HIDDEN_OUTPUTS = {"edge_contact_ratio"}

st.set_page_config(page_title="Ceramic AE Demo", layout="wide")

INPUT_LABELS = {
    "standoff_height_mm": "Standoff height (mm)",
    "flat_axis_speed_mm_s": "Flat axis speed (mm/s)",
    "extrusion_flow_pct": "Extrusion flowrate (%)",
    "mixture_quality_vol_pct": "Mixture quality (vol%)",
    "dry_time_s": "Dry time between layers (s)",
    "interlayer_z_mm": "Interlayer Z move (mm)",
}

OUTPUT_LABELS = {
    "print_area_ratio": "Print area ratio",
    "square_coverage": "Square coverage",
    "diagonal_coverage": "Diagonal coverage",
    "overspill_ratio": "Overspill ratio",
    "continuity_score": "Continuity score",
    "layer_balance": "Layer balance",
    "template_fill_ratio": "Template fill ratio",
}


ROLE_LABELS = {"active": "actively optimized", "context": "campaign/context", "discrete": "discrete/setup", "setup": "setup"}
SETUP_LABELS = {"nozzle_diameter_mm": "Nozzle diameter (mm)", "exclude_skirt": "Exclude skirt from reference"}


def input_label_with_role(name: str, config) -> str:
    """
    Return input label with role.

    Args:
        name (str): Input value for name.
        config (Any): Input value for config.

    Returns:
        str: Return value produced by input label with role.
    """
    base = INPUT_LABELS.get(name, name)
    role = config.input_roles.get(name, "active")
    if role == "active":
        return base
    return f"{base} [{ROLE_LABELS.get(role, role)}]"


def format_roles_summary(config) -> str:
    """
    Format and return roles summary.

    Args:
        config (Any): Input value for config.

    Returns:
        str: Return value produced by format roles summary.
    """
    groups = {}
    for name in config.input_names:
        role = config.input_roles.get(name, 'active')
        groups.setdefault(role, []).append(INPUT_LABELS.get(name, name))
    parts = []
    for role in ['active', 'context', 'discrete', 'setup']:
        vals = groups.get(role)
        if vals:
            parts.append(f"{ROLE_LABELS.get(role, role)}: " + ', '.join(vals))
    return ' | '.join(parts)


def visible_output_items(data: dict[str, float]) -> dict[str, float]:
    """
    Return visible output items.

    Args:
        data (dict[str, float]): Input value for data.

    Returns:
        dict[str, float]: Return value produced by visible output items.
    """
    return {k: v for k, v in data.items() if k not in HIDDEN_OUTPUTS}



def format_input_value(name: str, value, config) -> str:
    """
    Format and return input value.

    Args:
        name (str): Input value for name.
        value (Any): Input value for value.
        config (Any): Input value for config.

    Returns:
        str: Return value produced by format input value.
    """
    if value is None:
        return "-"
    decimals = config.input_decimals.get(name, 3)
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)



def format_output_value(value) -> str:
    """
    Format and return output value.

    Args:
        value (Any): Input value for value.

    Returns:
        str: Return value produced by format output value.
    """
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)



def records_to_df(records, config):
    """
    Return records to df.

    Args:
        records (Any): Input value for records.
        config (Any): Input value for config.

    Returns:
        Any: Return value produced by records to df.
    """
    rows = []
    for idx, r in enumerate(records):
        row = {
            "idx": idx,
            "experiment_type": r.experiment_type,
            "timestamp": r.timestamp.isoformat(timespec="seconds"),
            "source_filename": r.metadata.get("source_filename", Path(r.image_path or "").name),
            "image_path": r.image_path,
            "notes": r.notes or "",
        }
        for k, v in r.inputs.items():
            row[f"in_{k}"] = v
        for k, v in visible_output_items(r.outputs).items():
            row[f"out_{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        for name in config.input_names:
            col = f"in_{name}"
            if col in df.columns:
                df[col] = df[col].astype(float).round(config.input_decimals.get(name, 3))
    return df



def save_uploaded_file(uploaded_file, suffix_override: str | None = None) -> str:
    """
    Save uploaded file.

    Args:
        uploaded_file (Any): Input value for uploaded file.
        suffix_override (str | None): Input value for suffix override.

    Returns:
        str: Return value produced by save uploaded file.
    """
    suffix = suffix_override or Path(uploaded_file.name).suffix or ".png"
    tmp_dir = APP_ROOT / "uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(delete=False, suffix=suffix, dir=tmp_dir) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name



def save_pil_image(image: Image.Image, suffix: str = ".png") -> str:
    """
    Save pil image.

    Args:
        image (Image.Image): Input value for image.
        suffix (str): Input value for suffix.

    Returns:
        str: Return value produced by save pil image.
    """
    tmp_dir = APP_ROOT / "uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(delete=False, suffix=suffix, dir=tmp_dir) as tmp:
        image.save(tmp.name)
        return tmp.name



def safe_image(image, caption: str | None = None):
    """
    Return safe image.

    Args:
        image (Any): Input value for image.
        caption (str | None): Input value for caption.

    Returns:
        Any: Return value produced by safe image.
    """
    base_kwargs = {}
    if caption is not None:
        base_kwargs["caption"] = caption
    for extra_kwargs in (
        {"use_container_width": True},
        {"use_column_width": True},
        {},
    ):
        try:
            st.image(image, **base_kwargs, **extra_kwargs)
            return
        except TypeError:
            continue



def safe_dataframe(df: pd.DataFrame):
    """
    Return safe dataframe.

    Args:
        df (pd.DataFrame): Input value for df.

    Returns:
        Any: Return value produced by safe dataframe.
    """
    for kwargs in (
        {"use_container_width": True, "hide_index": True},
        {"use_container_width": True},
        {"hide_index": True},
        {},
    ):
        try:
            st.dataframe(df, **kwargs)
            return
        except TypeError:
            continue



def safe_button(label: str, **kwargs):
    """
    Return safe button.

    Args:
        label (str): Input value for label.
        **kwargs (Any): Input value for **kwargs.

    Returns:
        Any: Return value produced by safe button.
    """
    try:
        return st.button(label, **kwargs)
    except TypeError:
        kwargs.pop("type", None)
        return st.button(label, **kwargs)



def config_input_widget(col, name: str, config, value_override=None):
    """
    Return config input widget.

    Args:
        col (Any): Input value for col.
        name (str): Input value for name.
        config (Any): Input value for config.
        value_override (Any): Input value for value override.

    Returns:
        Any: Return value produced by config input widget.
    """
    lo, hi = config.input_bounds[name]
    default = value_override if value_override is not None else 0.5 * (lo + hi)
    step = float(config.input_steps.get(name, 0.1 if hi - lo <= 5 else 1.0))
    fmt = f"%.{config.input_decimals.get(name, 3)}f"
    return col.number_input(
        input_label_with_role(name, config),
        min_value=float(lo),
        max_value=float(hi),
        value=float(default),
        step=step,
        format=fmt,
    )



def format_metric_block(title: str, data: dict[str, float], label_map: dict[str, str], config=None, is_input: bool = False):
    """
    Format and return metric block.

    Args:
        title (str): Input value for title.
        data (dict[str, float]): Input value for data.
        label_map (dict[str, str]): Input value for label map.
        config (Any): Input value for config.
        is_input (bool): Input value for is input.

    Returns:
        Any: Return value produced by format metric block.
    """
    st.markdown(f"**{title}**")
    visible = visible_output_items(data) if not is_input else data
    if not visible:
        st.caption("No values available.")
        return
    for key, value in visible.items():
        label = label_map.get(key, key)
        rendered = format_input_value(key, value, config) if is_input and config is not None else format_output_value(value)
        st.write(f"{label}: {rendered}")


def render_metric_interpretations(data: dict[str, float], config):
    """
    Return render metric interpretations.

    Args:
        data (dict[str, float]): Input value for data.
        config (Any): Input value for config.

    Returns:
        Any: Return value produced by render metric interpretations.
    """
    visible = visible_output_items(data)
    if not visible:
        return
    st.markdown("**Metric interpretation**")
    for key, value in visible.items():
        info = summarize_metric(key, float(value), config.target_outputs.get(key) if config is not None else None)
        st.write(f"{OUTPUT_LABELS.get(key, key)} — {info['label']}: {info['message']}")


def render_recommendation_interpretation(rec):
    """
    Return render recommendation interpretation.

    Args:
        rec (Any): Input value for rec.

    Returns:
        Any: Return value produced by render recommendation interpretation.
    """
    st.markdown("**Recommendation interpretation**")
    st.write(f"Mode: {recommendation_mode_label(rec.confidence)}")
    st.write(recommendation_message(rec.confidence))
    st.write(f"Support: {support_level_label(rec.confidence)}")
    st.write(support_level_message(rec.confidence))


def render_effect_summary(score: float, input_name: str, output_name: str):
    """
    Return render effect summary.

    Args:
        score (float): Input value for score.
        input_name (str): Input value for input name.
        output_name (str): Input value for output name.

    Returns:
        Any: Return value produced by render effect summary.
    """
    label = effect_strength_label(score)
    st.write(f"Effect strength: {label}")
    st.write(effect_strength_message(score, INPUT_LABELS.get(input_name, input_name), OUTPUT_LABELS.get(output_name, output_name)))


def crop_image_ui(uploaded_file):
    """
    Return crop image ui.

    Args:
        uploaded_file (Any): Input value for uploaded file.

    Returns:
        Any: Return value produced by crop image ui.
    """
    image = Image.open(uploaded_file).convert("RGB")
    width, height = image.size
    st.markdown("**Optional manual crop override**")
    st.caption("Use this when the automatic crop locks onto the wrong region. The preview updates live.")
    use_manual_crop = st.checkbox("Manually crop before processing", value=False)
    if not use_manual_crop:
        return None, image

    c1, c2 = st.columns(2)
    with c1:
        x0 = st.slider("Left", min_value=0, max_value=max(0, width - 1), value=0, step=1)
        y0 = st.slider("Top", min_value=0, max_value=max(0, height - 1), value=0, step=1)
    with c2:
        x1 = st.slider("Right", min_value=1, max_value=width, value=width, step=1)
        y1 = st.slider("Bottom", min_value=1, max_value=height, value=height, step=1)

    x0 = min(x0, x1 - 1)
    y0 = min(y0, y1 - 1)
    cropped = image.crop((x0, y0, x1, y1))
    safe_image(cropped, caption=f"Manual crop preview: x=({x0}, {x1}), y=({y0}, {y1})")
    crop_meta = {
        "manual_crop_enabled": True,
        "manual_crop_box": {"left": int(x0), "top": int(y0), "right": int(x1), "bottom": int(y1)},
        "original_image_size": {"width": width, "height": height},
    }
    return crop_meta, cropped



def make_record_label(idx, record):
    """
    Build and return record label.

    Args:
        idx (Any): Input value for idx.
        record (Any): Input value for record.

    Returns:
        Any: Return value produced by make record label.
    """
    source = record.metadata.get("source_filename", Path(record.image_path or "").name)
    timestamp = record.timestamp.isoformat(timespec="seconds")
    return f"#{idx} | {timestamp} | {source}"



def build_history_plot(df: pd.DataFrame, x_key: str, y_key: str, config):
    """
    Build and return history plot.

    Args:
        df (pd.DataFrame): Input value for df.
        x_key (str): Input value for x key.
        y_key (str): Input value for y key.
        config (Any): Input value for config.

    Returns:
        Any: Return value produced by build history plot.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    if x_key == "idx":
        plot_df = df[["idx", y_key]].dropna().copy()
        ax.plot(plot_df["idx"], plot_df[y_key], marker="o")
        ax.set_xlabel("Sample index")
    else:
        plot_df = df[[x_key, y_key]].dropna().copy().sort_values(by=x_key)
        ax.scatter(plot_df[x_key], plot_df[y_key])
        ax.set_xlabel(INPUT_LABELS.get(x_key.replace("in_", ""), x_key))
    ax.set_ylabel(OUTPUT_LABELS.get(y_key.replace("out_", ""), y_key))
    ax.set_title(f"{ax.get_ylabel()} vs {ax.get_xlabel()}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fit_model_for_visualization(records, config):
    """
    Fit model for visualization.

    Args:
        records (Any): Input value for records.
        config (Any): Input value for config.

    Returns:
        Any: Return value produced by fit model for visualization.
    """
    complete_records = filter_complete_records(records, config.output_names)
    if len(complete_records) < 2:
        raise ValueError("At least two complete samples are needed to fit a learned relationship plot.")
    X, Y = build_dataset(records=complete_records, input_names=config.input_names, output_names=config.output_names)
    model = _build_model(config)
    model.fit(X, Y, input_names=config.input_names)
    return model, complete_records


def display_fixed_inputs_summary(fixed_inputs: dict[str, float], varied_input: str, config):
    """
    Return display fixed inputs summary.

    Args:
        fixed_inputs (dict[str, float]): Input value for fixed inputs.
        varied_input (str): Input value for varied input.
        config (Any): Input value for config.

    Returns:
        Any: Return value produced by display fixed inputs summary.
    """
    shown = {}
    for name in config.input_names:
        if name == varied_input:
            continue
        shown[INPUT_LABELS.get(name, name)] = format_input_value(name, fixed_inputs[name], config)
    st.caption("Other inputs held fixed at: " + ", ".join(f"{k}={v}" for k, v in shown.items()))


st.title("Ceramic Slurry AE Demo")
st.caption("Track-aware autonomous experimentation for single-layer and two-layer CODE samples")

with st.sidebar:
    st.header("Session Settings")
    track = st.radio(
        "Experiment track",
        ["two_layer", "single_layer"],
        format_func=lambda x: TRACK_LABELS.get(x, x),
        index=0,
    )
    store_path = st.text_input("Store path", value=DEFAULT_STORE)
    artifact_dir = st.text_input("Artifact directory", value=DEFAULT_ARTIFACTS)
    model_type = st.selectbox("Model", ["polynomial", "gp", "nn"], index=0)
    controller_type = st.selectbox("Controller", ["hybrid", "mpc", "bayesian"], index=0)
    n_grid = st.slider("Per-dimension grid density", min_value=3, max_value=10, value=4 if track == "two_layer" else 5, step=1)
    show_debug = st.checkbox("Show raw record metadata", value=False)

service = BackendService(store_path=store_path, artifact_dir=artifact_dir)
base_config = make_config_for_track(track)
config = with_runtime_choices(base_config, model_type=model_type, controller_type=controller_type, n_grid=n_grid)
records = service.list_records(experiment_type=track)
with st.sidebar:
    st.caption(format_roles_summary(config))
    st.caption(f"Default nozzle diameter for G-code reference: {config.setup_defaults.get('nozzle_diameter_mm', 1.0):.1f} mm")

setup_tab, sample_tab, analysis_tab = st.tabs(["Setup", "Sample", "Analysis"])

setup_state_key = f"gcode_setup_{track}"
setup_state = st.session_state.setdefault(setup_state_key, {
    "gcode_path": None,
    "source_filename": None,
    "selected_layers": [],
    "selected_types": [],
    "exclude_skirt": bool(config.setup_defaults.get('exclude_skirt', True)),
    "nozzle_diameter_mm": float(config.setup_defaults.get('nozzle_diameter_mm', 1.0)),
})

with setup_tab:
    st.subheader("Reference Setup")
    st.caption("Set up the G-code-derived reference here. The preview now behaves more like a slicer view: thin toolpath centerlines, a light deposited-width envelope, and size markings in millimeters.")
    gcode_upload = st.file_uploader("Optional G-code reference (.gcode)", type=["gcode", "txt"], key=f"gcode_setup_upload_{track}")
    exclude_skirt_setup = st.checkbox("Exclude skirt from G-code reference", value=bool(setup_state.get('exclude_skirt', True)), key=f"gcode_exclude_skirt_{track}")
    nozzle_setup = st.number_input("Nozzle diameter used for reference rendering (mm)", min_value=0.1, max_value=5.0, value=float(setup_state.get('nozzle_diameter_mm', config.setup_defaults.get('nozzle_diameter_mm', 1.0))), step=0.1, format="%.1f", key=f"gcode_nozzle_{track}")

    if gcode_upload is not None:
        setup_state['gcode_path'] = save_uploaded_file(gcode_upload, suffix_override='.gcode')
        setup_state['source_filename'] = gcode_upload.name
    gcode_path_for_preview = setup_state.get('gcode_path')

    if gcode_path_for_preview and Path(gcode_path_for_preview).exists():
        try:
            parsed_gcode = parse_gcode_segments(gcode_path_for_preview, layers=None, exclude_skirt=False)
            available_layers = parsed_gcode.layers
            default_layers = setup_state.get('selected_layers') or (available_layers[:1] if track == 'single_layer' else available_layers[:2])
            default_layers = [v for v in default_layers if v in available_layers]
            selected_reference_layers = st.multiselect(
                "Reference layers to use",
                options=available_layers,
                default=default_layers,
                key=f"gcode_layers_{track}",
            )
            available_types = [t for t in parsed_gcode.available_types if not (exclude_skirt_setup and 'SKIRT' in t)]
            default_types = setup_state.get('selected_types') or [t for t in available_types if t in {'SKIN', 'FILL'}]
            if not default_types:
                default_types = [t for t in available_types if t != 'WALL-OUTER'] or available_types
            default_types = [t for t in default_types if t in available_types]
            selected_reference_types = st.multiselect(
                "G-code feature types to include",
                options=available_types,
                default=default_types,
                key=f"gcode_types_{track}",
                help="Use SKIN/FILL to focus on the printed interior pattern. Include WALL-OUTER only if you want the outer boundary too.",
            )
            preview_img = None
            if selected_reference_layers and selected_reference_types:
                preview_img = render_reference_preview(
                    gcode_path_for_preview,
                    layers=selected_reference_layers,
                    nozzle_diameter_mm=float(nozzle_setup),
                    exclude_skirt=exclude_skirt_setup,
                    include_types=selected_reference_types,
                    size=(500, 500),
                )
                safe_image(preview_img, caption="Reference preview: centerlines + light deposited-width envelope + mm size markings")
                st.caption("To match the printed sample more closely, start with SKIN/FILL and leave WALL-OUTER unchecked. The preview dimensions come directly from the selected G-code footprint.")
                parsed_selected = parse_gcode_segments(
                    gcode_path_for_preview,
                    layers=selected_reference_layers,
                    exclude_skirt=exclude_skirt_setup,
                    include_types=selected_reference_types,
                )
                nom_dx = parsed_selected.bbox_xy[1] - parsed_selected.bbox_xy[0]
                nom_dy = parsed_selected.bbox_xy[3] - parsed_selected.bbox_xy[2]
                inferred_width = min(
                    float(parsed_selected.metadata.get('infill_line_width', nozzle_setup)),
                    float(parsed_selected.metadata.get('line_width', nozzle_setup)),
                    float(nozzle_setup),
                )
                st.write(f"Nominal footprint: {nom_dx:.1f} mm x {nom_dy:.1f} mm")
                st.write(f"Preview line width: {inferred_width:.1f} mm")
            setup_state.update({
                'gcode_path': gcode_path_for_preview,
                'source_filename': setup_state.get('source_filename'),
                'selected_layers': [int(v) for v in selected_reference_layers],
                'selected_types': [str(v) for v in selected_reference_types],
                'exclude_skirt': bool(exclude_skirt_setup),
                'nozzle_diameter_mm': float(nozzle_setup),
            })
            st.markdown("**Current reference setup**")
            st.write(f"Source file: {setup_state.get('source_filename', Path(gcode_path_for_preview).name)}")
            st.write(f"Layers: {setup_state.get('selected_layers', [])}")
            st.write(f"Included types: {setup_state.get('selected_types', [])}")
            st.write(f"Nozzle diameter: {setup_state.get('nozzle_diameter_mm', 1.0):.1f} mm")
        except Exception as exc:
            st.warning(f"Could not parse G-code reference: {exc}")
    else:
        st.info("Upload a G-code file here if you want the app to use a toolpath-derived reference instead of the fallback geometric template.")

with sample_tab:
    st.subheader("1. Ingest a Sample")
    st.write(f"Active track: **{TRACK_LABELS[track]}**")
    st.caption(
        "Two-layer files can be auto-parsed from names like `0.375mm 45mm/s 220% 38vol% 20sec 0.5mm.png`. "
        "Single-layer files can omit dry-time and interlayer-Z terms."
    )

    uploaded = st.file_uploader("Sample image (.png, .jpg, .tif)", type=["png", "jpg", "jpeg", "tif", "tiff"], key=f"sample_upload_{track}")
    parsed_defaults = {}
    parse_error = None
    auto_parse = st.checkbox("Auto-parse inputs from filename when possible", value=True, key=f"auto_parse_{track}")
    crop_meta = None
    cropped_preview = None

    if uploaded is not None:
        safe_image(uploaded, caption="Uploaded image")
        crop_meta, cropped_preview = crop_image_ui(uploaded)

    if uploaded is not None and auto_parse:
        try:
            parsed_defaults = parse_inputs_from_filename(uploaded.name, experiment_type=track)
            st.success("Filename parsed successfully. You can still override the values below.")
            st.json(parsed_defaults)
        except FilenameParseError as exc:
            parse_error = str(exc)
            st.info(parse_error)

    current_ref = st.session_state.get(setup_state_key, {})
    if current_ref.get('gcode_path') and current_ref.get('selected_layers'):
        st.caption(f"Using setup reference: {current_ref.get('source_filename', Path(current_ref['gcode_path']).name)} | layers={current_ref.get('selected_layers')} | types={current_ref.get('selected_types', [])}")

    with st.form("ingest_form", clear_on_submit=False):
        form_cols = st.columns(3)
        values = {}
        for i, name in enumerate(config.input_names):
            values[name] = config_input_widget(form_cols[i % 3], name, config, parsed_defaults.get(name))
        notes = st.text_area("Notes", value="")
        submitted = st.form_submit_button("Process and Store Sample")

    st.caption("Optimization roles: " + format_roles_summary(config))

    if submitted:
        if uploaded is None:
            st.error("Please upload an image first.")
        else:
            if cropped_preview is not None and crop_meta is not None:
                saved_path = save_pil_image(cropped_preview)
            else:
                saved_path = save_uploaded_file(uploaded)
            metadata = {
                "source_filename": uploaded.name,
                "filename_parse_error": parse_error,
                "auto_parse_enabled": auto_parse,
                "setup": {
                    "nozzle_diameter_mm": float(current_ref.get('nozzle_diameter_mm', config.setup_defaults.get('nozzle_diameter_mm', 1.0))),
                    "exclude_skirt": bool(current_ref.get('exclude_skirt', True)),
                },
            }
            reference_spec = None
            if current_ref.get('gcode_path') and current_ref.get('selected_layers'):
                reference_spec = {
                    "gcode_path": str(current_ref['gcode_path']),
                    "selected_layers": [int(v) for v in current_ref.get('selected_layers', [])],
                    "selected_types": [str(v) for v in current_ref.get('selected_types', [])],
                    "exclude_skirt": bool(current_ref.get('exclude_skirt', True)),
                    "nozzle_diameter_mm": float(current_ref.get('nozzle_diameter_mm', config.setup_defaults.get('nozzle_diameter_mm', 1.0))),
                }
                metadata["gcode_reference"] = {k: v for k, v in reference_spec.items()}
                metadata["gcode_reference"]["source_filename"] = current_ref.get('source_filename', Path(current_ref['gcode_path']).name)
            if crop_meta:
                metadata.update(crop_meta)
            record = service.ingest_sample(
                image_path=saved_path,
                inputs=values,
                experiment_type=track,
                notes=notes,
                metadata=metadata,
                reference_spec=reference_spec,
            )
            st.success("Sample ingested and stored.")
            format_metric_block("Extracted outputs", record.outputs, OUTPUT_LABELS)
            render_metric_interpretations(record.outputs, config)
            if record.metadata.get("roi_path"):
                safe_image(record.metadata["roi_path"], caption="Auto-cropped ROI")
            if record.metadata.get("overlay_path"):
                safe_image(record.metadata["overlay_path"], caption="Cropped sample debug overlay (reference band + dotted toolpath + observed boundary/centerline)")
            if record.metadata.get("reference_preview_path"):
                safe_image(record.metadata["reference_preview_path"], caption="Rendered G-code reference")
            if record.metadata.get("mask_path"):
                safe_image(record.metadata["mask_path"], caption="Segmented slurry mask")
            records = service.list_records(experiment_type=track)

    st.subheader("Stored Samples")
    if records:
        df = records_to_df(records, config)
        view_cols = [
            "idx",
            "timestamp",
            "source_filename",
            *[c for c in df.columns if c.startswith("in_")],
            *[c for c in df.columns if c.startswith("out_")],
            "notes",
        ]
        safe_dataframe(df[view_cols])

        selected_idx = st.selectbox(
            "Browse stored sample",
            options=list(range(len(records))),
            format_func=lambda i: make_record_label(i, records[i]),
            index=len(records) - 1,
            key=f"browse_{track}",
        )
        selected = records[selected_idx]

        sample_cols = st.columns([1.0, 1.0])
        with sample_cols[0]:
            format_metric_block("Inputs", selected.inputs, INPUT_LABELS, config=config, is_input=True)
            format_metric_block("Extracted outputs", selected.outputs, OUTPUT_LABELS)
            render_metric_interpretations(selected.outputs, config)
            if selected.notes:
                st.markdown("**Notes**")
                st.write(selected.notes)
            st.markdown("**Quick metadata**")
            st.write(f"Track: {selected.experiment_type}")
            st.write(f"Timestamp: {selected.timestamp.isoformat(timespec='seconds')}")
            st.write(f"Source file: {selected.metadata.get('source_filename', Path(selected.image_path or '').name)}")
            setup_meta = selected.metadata.get('setup', {}) or {}
            if setup_meta:
                st.write(f"Nozzle diameter: {setup_meta.get('nozzle_diameter_mm', '-') } mm")
            ref_meta = selected.metadata.get('reference', selected.metadata.get('gcode_reference', {})) or {}
            if ref_meta:
                st.write(f"Reference mode: {ref_meta.get('reference_mode', 'gcode')}")
                st.write(f"Reference layers: {ref_meta.get('selected_layers', [])}")
                st.write(f"Reference types: {ref_meta.get('selected_types', [])}")
            if selected.metadata.get("manual_crop_enabled"):
                st.write(f"Manual crop: {selected.metadata.get('manual_crop_box')}")
        with sample_cols[1]:
            if selected.image_path and Path(selected.image_path).exists():
                safe_image(selected.image_path, caption="Stored sample image")
            if selected.metadata.get("overlay_path") and Path(selected.metadata["overlay_path"]).exists():
                safe_image(selected.metadata["overlay_path"], caption="Stored cropped-sample debug overlay")
            if selected.metadata.get("reference_preview_path") and Path(selected.metadata["reference_preview_path"]).exists():
                safe_image(selected.metadata["reference_preview_path"], caption="Stored G-code reference preview")

        if show_debug:
            st.markdown("**Raw metadata**")
            st.json(selected.metadata)

        action_cols = st.columns(3)
        if action_cols[0].button("Refresh records"):
            records = service.list_records(experiment_type=track)
            st.rerun() if hasattr(st, "rerun") else None
        if action_cols[1].button("Delete selected sample"):
            service.delete_record(experiment_type=track, record_index=selected_idx)
            st.warning("Selected sample deleted.")
            if hasattr(st, "rerun"):
                st.rerun()
        if action_cols[2].button("Clear this track"):
            service.reset(experiment_type=track)
            st.warning(f"All stored records for {TRACK_LABELS[track]} were cleared.")
            if hasattr(st, "rerun"):
                st.rerun()
    else:
        st.info("No samples stored yet for this track.")

with analysis_tab:
    st.subheader("2. Fit Model and Recommend the Next Experiment")
    st.markdown("**Target outputs for this track**")
    st.json(config.target_outputs)
    st.caption(
        "Recommendations now stay inside the data-supported range for each variable. Inputs with no variation in the stored data are held fixed, context/setup variables are not actively optimized, and suggested values are snapped to printer-friendly increments."
    )

    if safe_button("Run recommendation", type="primary"):
        try:
            result = service.recommend_next(config)
            rec = result.recommendation
            st.success("Recommendation generated.")
            metric_cols = st.columns(2)
            with metric_cols[0]:
                format_metric_block("Suggested inputs", rec.inputs, INPUT_LABELS, config=config, is_input=True)
                format_metric_block("Predicted outputs", rec.predicted_outputs, OUTPUT_LABELS)
            with metric_cols[1]:
                st.markdown("**Cost / confidence**")
                st.json(
                    {
                        "total_cost": rec.total_cost,
                        "quality_cost": rec.quality_cost,
                        "movement_cost": rec.movement_cost,
                        "uncertainty_cost": rec.uncertainty_cost,
                        "confidence": rec.confidence,
                        "nearest_distance": rec.nearest_distance,
                    }
                )
                render_recommendation_interpretation(rec)
            render_metric_interpretations(rec.predicted_outputs, config)
            st.text(result.model_summary)
        except Exception as exc:
            st.error(f"Could not generate recommendation: {exc}")

    st.subheader("Learned relationship plot")
    st.caption("This is the only plot view shown now. It varies one input and overlays all output metrics on the same 0 to 1 scale, with observed sample points still visible.")
    if records:
        chosen_input = st.selectbox(
            "Input variable",
            config.input_names,
            index=0,
            format_func=lambda x: INPUT_LABELS.get(x, x),
            key=f"combined_input_{track}",
        )
        complete_records = filter_complete_records(records, config.output_names)
        fixed_source = st.selectbox(
            "Hold other inputs at",
            ["Latest sample", "Selected stored sample"],
            index=0,
            key=f"fixed_source_{track}",
        )
        fixed_inputs = default_fixed_inputs(config, complete_records) if complete_records else default_fixed_inputs(config, records)
        if fixed_source == "Selected stored sample":
            base_idx = st.selectbox(
                "Reference sample",
                options=list(range(len(records))),
                format_func=lambda i: make_record_label(i, records[i]),
                index=len(records) - 1,
                key=f"ref_sample_{track}",
            )
            fixed_inputs = {name: float(records[base_idx].inputs[name]) for name in config.input_names}

        try:
            model, complete_records = fit_model_for_visualization(records, config)
            fig, slice_results = build_one_input_many_outputs_plot(
                model=model,
                config=config,
                records=complete_records,
                varied_input=chosen_input,
                fixed_inputs=fixed_inputs,
                output_names=list(config.output_names),
                input_labels=INPUT_LABELS,
                output_labels=OUTPUT_LABELS,
            )
            st.pyplot(fig)
            display_fixed_inputs_summary(fixed_inputs, chosen_input, config)
            supported = supported_input_range(complete_records, config, chosen_input)
            if supported is not None:
                st.caption(f"Data-supported range for {INPUT_LABELS.get(chosen_input, chosen_input)}: {format_input_value(chosen_input, supported[0], config)} to {format_input_value(chosen_input, supported[1], config)}")
            mean_support = float(sum(sd['support_score'] for sd in slice_results.values()) / max(len(slice_results), 1))
            st.write(f"Slice support: {support_level_label(mean_support)}")
            st.write(support_level_message(mean_support))
            latest = records[-1]
            format_metric_block("Latest sample outputs", latest.outputs, OUTPUT_LABELS)
            render_metric_interpretations(latest.outputs, config)
            if latest.image_path and Path(latest.image_path).exists():
                safe_image(latest.image_path, caption="Latest uploaded sample")
        except Exception as exc:
            st.info(f"Could not build the learned relationship plot yet: {exc}")
    else:
        st.info("Ingest at least one sample on this track to view the learned relationship plot and run the loop.")

if show_debug and records:
    st.subheader("Debug: Raw Record Metadata")
    for i, record in enumerate(records):
        with st.expander(f"Record {i}"):
            st.json(
                {
                    "experiment_type": record.experiment_type,
                    "inputs": record.inputs,
                    "outputs": record.outputs,
                    "image_path": record.image_path,
                    "notes": record.notes,
                    "metadata": record.metadata,
                }
            )

st.markdown("---")
st.markdown("**Run locally:** `streamlit run streamlit_app.py`")
