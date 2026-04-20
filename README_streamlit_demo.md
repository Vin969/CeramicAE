# Ceramic AE App for CODE Printing

## Overview

This project is a **closed-loop autonomous experimentation (AE) application** for ceramic slurry printing on the **Ceramic On-Demand Extrusion (CODE)** platform. The app takes in process settings and a sample image, extracts quantitative print-quality metrics, stores the result as a structured experiment record, fits a surrogate model from inputs to outputs, and recommends the next experiment to try.

At a high level, the application is trying to reduce manual trial-and-error during ceramic printing by turning each print into data that can be reused for the next decision.

---

## Project motivation and lineage

The project builds on two connected ideas:

1. **Prior CODE defect-detection work**
   - The earlier project work focused on machine-learning-based defect detection for the CODE printer using image capture, segmentation, and corrective action logic.
   - That work established the value of image-based monitoring and parameter updates for ceramic printing.

2. **Current AE / control-oriented framing**
   - The current app shifts the focus from defect classification to **experiment-level decision making**.
   - Instead of only classifying prints, the system now treats each experiment as one point in a closed loop:

```text
input settings -> print -> image -> feature extraction -> model update -> next suggested settings
```

The project is framed as a **small-data, interpretable, control-inspired experimentation tool** rather than a large end-to-end image AI system.

---

## What problem the app is trying to solve

Ceramic slurry printing is nonlinear, messy, and time-consuming to tune by hand. Process settings interact with material behavior, drying, and multi-layer deposition. This app is designed to help with that by:

- organizing experiments consistently
- extracting repeatable image-based quality metrics
- learning a mapping from process settings to print outcomes
- recommending the next experiment in a structured way

The current app is especially aimed at **limited-data experimentation**, where every print matters.

---

## Core idea in one paragraph

The application models the printing workflow as a closed-loop experiment-selection problem. A user defines an experiment setup, uploads or captures a sample image, and provides the process inputs that produced that sample. The app processes the image, extracts geometry-aware quality metrics, stores the experiment, and rebuilds a dataset from all stored experiments. A surrogate model is then fit to approximate the mapping from process inputs to output metrics. A controller or recommender uses that model to choose the next candidate input settings. The result is a lightweight autonomous experimentation loop that combines image processing, machine learning, and control-inspired decision logic.

---

## Main user workflow

### 1. Set up the experiment
The user defines or reviews:
- experiment track (single-layer or two-layer)
- active vs more rigid variables
- default process/context values
- G-code reference and selected layers
- model and controller settings

### 2. Ingest a sample
The user:
- uploads a sample image
- optionally crops it manually
- lets the app auto-parse values from the filename or enters them manually
- processes and stores the sample

### 3. Review the processed result
The app shows:
- cropped region of interest
- processed overlay on the cropped photo
- extracted metrics
- stored metadata

### 4. Generate the next recommendation
The app:
- rebuilds the dataset from stored experiments
- fits the chosen model
- runs the selected controller
- proposes the next experiment

### 5. Inspect learned behavior
The app visualizes how one chosen input affects all output metrics on a shared 0 to 1 scale.

---

## Current experiment tracks

### Single-layer tuning
This track focuses on the base deposited square-like pattern only.

Typical goals:
- improve continuity
- reduce overspill
- increase square-path coverage

### Two-layer tuning
This track includes the square base layer plus a diagonal top layer.

Typical goals:
- preserve first-layer structure
- characterize second-layer deposition
- study dry-time and interlayer effects
- compare intended and observed two-layer geometry

---

## Inputs used by the app

The current process inputs are stored in this order:

1. `standoff_height_mm`
2. `flat_axis_speed_mm_s`
3. `extrusion_flow_pct`
4. `mixture_quality_vol_pct`
5. `dry_time_s`
6. `interlayer_z_mm`

The project has also discussed the idea of separating variables into roles such as:
- **active variables**: easy to tune from run to run
- **rigid or context variables**: fixed during a campaign
- **discrete setup variables**: selectable but not smoothly tunable

Examples of more rigid or setup-like variables include nozzle diameter and slurry formulation.

---

## Output metrics extracted from images

The app extracts geometry-aware metrics from the processed sample image. The current metric set includes:

- `square_coverage`
- `diagonal_coverage`
- `overspill_ratio`
- `continuity_score`
- `print_area_ratio`
- `layer_balance`
- `template_fill_ratio`

These are ratio-like metrics, so they are naturally suited to a shared 0 to 1 plotting scale.

### Metric intuition
- **square_coverage**: how much of the expected square-path region contains material
- **diagonal_coverage**: how much of the expected diagonal region contains material
- **overspill_ratio**: how much material lies outside the intended region
- **continuity_score**: how connected the printed material is inside the intended region
- **print_area_ratio**: how much of the cropped region is occupied by material
- **layer_balance**: how balanced the square and diagonal layer appearances are
- **template_fill_ratio**: how much of the intended pattern is occupied by material

---

## Image-processing pipeline

The image-processing side of the app is designed to turn a sample photo into structured information.

### Current processing steps
1. Load the sample image.
2. Optionally apply a manual crop override.
3. Compute a rough material segmentation.
4. Use the **square patch as a registration anchor** when available.
5. Build a final crop around the aligned square region.
6. Render or align the G-code-derived reference to that crop.
7. Compare observed print geometry to the expected reference.
8. Save processed artifacts and output metrics.

### Overlays and debug views
The processed sample overlay is intended to be a **photo-first alignment/debug view**, not just a mask. It can include:
- cropped sample photo
- expected square-path trace
- expected diagonal-path trace
- subtle expected-width envelope
- observed boundary trace
- observed dotted centerline

This is meant to help the user visually compare:
- what the print was supposed to do
- what the print appears to have done

---

## G-code reference support

A major part of the current app is the use of **G-code-derived references** rather than only hand-built geometric templates.

### Why G-code is used
The G-code contains:
- intended toolpath centerlines
- selected layer structure
- physical XY extent information
- slicer width and spacing information when available

That means the app can render a more realistic expected pattern for comparison than a generic hand-made square/diagonal template.

### Current G-code-related capabilities
- upload a G-code file
- choose layers of interest
- exclude skirt/toolpath types as needed
- preview the reference in a slicer-like style
- use the reference for alignment and metric extraction

### Current preview philosophy
The preview should behave more like a slicer view than a filled mask:
- thin centerlines represent the intended path
- a subtle width envelope represents approximate deposited width
- size markings in mm help interpret physical footprint

---

## Models available in the app

The app currently supports three model families.

### 1. Polynomial model
A simple regression baseline that fits polynomial features of the input settings.

Use this when:
- you want a simple baseline
- data is still very small
- you want fast fitting and easy troubleshooting

### 2. Gaussian process (GP) model
A small-data surrogate model that provides both a predicted mean and uncertainty.

Use this when:
- you want uncertainty-aware prediction
- you want more cautious recommendations
- you want meaningful learned relationship curves in well-supported regions

### 3. Neural network model
A small feedforward neural network with a **linear output layer**.

Use this when:
- you expect stronger nonlinear behavior
- you want more flexibility than polynomial regression
- your inputs and outputs are still structured numeric data

The hidden layers learn nonlinear relationships; the final linear layer outputs continuous metric values directly.

---

## Controllers / recommenders available in the app

The app currently supports three controller styles.

### 1. MPC-inspired controller
This controller tries to move the predicted outputs toward the target while avoiding large jumps in process settings.

Use this when:
- you want conservative, target-seeking recommendations
- you want to avoid large changes between runs

### 2. Bayesian controller
This controller balances predicted quality against exploration using uncertainty-aware logic.

Use this when:
- data is sparse
- you want the app to sample informative regions more aggressively

### 3. Hybrid controller
This controller combines the two ideas above.

Use this when:
- you want one default recommender that is both cautious and exploratory
- you want target-seeking behavior without ignoring model uncertainty

In practice, the hybrid controller is often the best general default for this project.

---

## Candidate generation and recommendation policy

The app does **not** blindly optimize over every possible value in the global bounds.

Instead, it tries to stay physically reasonable by:
- freezing variables with no meaningful variation in the stored data
- restricting search to data-supported ranges
- quantizing candidate settings to realistic machine increments

This helps avoid unrealistic recommendations such as unsupported intermediate values or fine decimal settings that do not reflect the actual printer workflow.

---

## Plotting and analysis philosophy

The plotting side of the app has been simplified to fit the metric scale and the decision-making workflow.

### Current main plot style
The app is focused on:
- **one chosen input** on the x-axis
- **all outputs** on the y-axis together
- shared 0 to 1 y-axis because the outputs are ratio-like metrics

This plot answers:
> If I change this one input, how do all the quality metrics move together?

### Relevance / interpretation ideas
The broader app direction also includes:
- relevance or effect-strength summaries
- qualitative interpretation of metrics and model outputs
- confidence / support descriptions instead of only raw numbers

The goal is to help users understand not just the value of a number, but what it means.

---

## Project architecture and code map

Below is the high-level code organization.

### Frontend
- `streamlit_app.py`
  - main Streamlit user interface
  - setup, sample intake, plotting, recommendation display

### Configs
- `configs/experiment_config.py`
- `configs/ceramic_tracks.py`
- `configs/ceramic_demo_config.py`

These define experiment tracks, variable sets, targets, and defaults.

### Parsing
- `core/parsing/sample_naming.py`

This module parses sample filenames into input values.

### Domain model
- `core/domain/experiment_record.py`

Defines the record structure for a single experiment.

### Storage
- `core/storage/experiment_store.py`
- `data/experiments.json`

These handle persistence of experiment records.

### Dataset construction
- `core/datasets/dataset_builder.py`

Builds the model-ready input/output matrices from stored records.

### Image processing and metrics
- `core/metrics/image_processor.py`

Handles segmentation, cropping, overlays, and metric extraction.

### G-code reference logic
- `core/reference/gcode_reference.py`

Handles parsing and rendering of G-code-derived references.

### Models
- `core/models/polynomial_model.py`
- `core/models/gaussian_process_model.py`
- `core/models/neural_network_model.py`
- `core/models/base_model.py`

### Controllers
- `core/control/mpc_controller.py`
- `core/control/bayesian_controller.py`
- `core/control/hybrid_controller.py`
- `core/control/candidate_generation.py`
- `core/control/base_controller.py`

### Orchestration
- `core/orchestration/ingest_sample.py`
- `core/orchestration/app_service.py`
- `core/orchestration/ae_loop.py`
- `core/orchestration/demo_data.py`

These modules connect the frontend, image processing, storage, modeling, and recommendation steps into one loop.

### Analysis helpers
- `core/analysis/model_slice_plot.py`
- `core/analysis/gp_slice_plot.py`
- `core/analysis/relevance.py`
- `core/analysis/interpretation.py`

These support plotting, relevance calculations, and qualitative interpretation.

---

## Data and artifacts

### Stored experiments
Experiments are stored in JSON form so they can be rebuilt into a dataset later.

### Saved artifacts
The app can save things like:
- cropped ROI images
- binary masks
- reference previews
- processed overlays

These are useful both for debugging and for visually checking whether the metrics make sense.

---

## Current strengths of the project

- modular architecture
- lightweight local app workflow
- small-data-friendly modeling options
- control-inspired recommendation logic
- image-based metric extraction
- G-code-aware references for intended geometry
- physically meaningful experiment records instead of only raw images

---

## Current limitations / known work in progress

This project is still evolving. Important limitations include:

- registration between G-code reference and observed print is still simplified
- full observed-vs-inferred layer-aware path reconstruction is not finished
- square-layer-first reasoning and diagonal-on-top reasoning are still being refined
- some overlay/debug views are still being tuned for readability
- significance-style statistics should be treated cautiously while datasets remain small

In other words, the app is already useful for structured experimentation, but it is still being refined as a research tool.

---

## How to run the app

From the project root:

```bash
streamlit run streamlit_app.py
```

If using a virtual environment, activate it first and make sure your dependencies are installed.

---

## Recommended use strategy

### If you want the safest starting point
- use the **polynomial** or **GP** model
- use the **hybrid** controller
- stay within a narrow, data-supported operating region

### If you want uncertainty-aware exploration
- use the **GP** model
- use the **hybrid** or **Bayesian** controller

### If you want to test nonlinear flexibility
- use the **NN** model
- pair it with the **hybrid** or **MPC-inspired** controller first

---

## Why this project matters

The long-term contribution of the project is not just a GUI for storing samples. The real contribution is the combination of:
- ceramic process knowledge
- image-based print evaluation
- surrogate modeling
- control-inspired recommendation
- and G-code-aware geometric reasoning

That combination moves the workflow from ad hoc manual tuning toward a more structured, reusable, and eventually more autonomous experimentation system.

---

## Suggested next steps

If the project continues in its current direction, the most valuable next improvements are likely:
- stronger layer-aware reference reasoning
- observed-vs-inferred path tracing
- richer relevance and support summaries
- cleaner setup-vs-execution UI separation
- improved alignment / registration
- more stable datasets across controlled campaigns

---

## Background references that shaped the project

This README is based on the project reports and architecture notes that describe:
- the original CODE machine-learning defect-detection work
- the current autonomous experimentation framing
- the control-oriented interpretation of experiment selection

Relevant materials include:
- the CODE / ML project reports and slides
- the ceramic AE system architecture notes
- the uploaded ML+MPC review papers used to support the current control framing

