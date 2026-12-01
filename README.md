# pyMoove

Python tools for analysing and predicting cow feeding-displacement events using sensor data.

## Installation

pyMoove requires Python 3.11 or later. Install the package from PyPI:

```bash
python -m pip install pymoove
```

If you already have it installed and want the latest release:

```bash
python -m pip install --upgrade pymoove
```

The PyPI distribution is named `pymoove`; in Python, import it as `pyMoove`.

## Quick start

The package provides tools for loading processed data, constructing feeding-displacement events, and extracting features. The data files are not included in the package; prepare them using the project's data-processing workflow first.

```python
from pyMoove import (
    build_feature_table,
    calculate_bin_position_statistics,
    load_processed_dataset,
)
from pyMoove.preprocessing import build_gos_event_table

# Point this to a directory containing the processed Parquet files.
data = load_processed_dataset("path/to/processed-data")

# Estimate each feeding bin's location, then build events and event features.
bin_ids = data["feeding"]["bin"].dropna().astype(int).unique().tolist()
bin_locations = calculate_bin_position_statistics(data, bins=bin_ids)

gos_events = build_gos_event_table(
    replacements=data["replacements"],
    positions=data["positions"],
)
features = build_feature_table(gos_events, bin_locations)

print(features.head())
```

`load_processed_dataset` currently expects the processed-data directory to contain:

- `rtls_cleaned_anispace.parquet`
- `Feed_251010.parquet`
- `feed_replacements_20251010.parquet`

`build_feature_table` returns numeric features for each event. Binary classification also requires labelled examples containing both classes; the event-building function does not create labels automatically.

## Main functionality

Import the event-level model factories from `pyMoove.models`:

```python
from pyMoove.models import (
    make_dummy_model,
    make_hist_gradient_boosting_model,
    make_logistic_regression_model,
    make_mlp_model,
    make_random_forest_model,
)
```

Evaluate binary-classifier probabilities and create evaluation plots with `pyMoove.evaluation`:

```python
from pyMoove.evaluation import (
    evaluate_binary_classifier,
    plot_confusion_matrix,
    plot_precision_recall_curve,
    plot_recall_sensitivity_curve,
    plot_roc_curve,
)
```

Other functionality is organized into modules, including `pyMoove.io`, `pyMoove.cleaning`, `pyMoove.calculations`, `pyMoove.statistics`, `pyMoove.interaction_detection`, and `pyMoove.plotting`.

For a notebook-based walkthrough, see [`example.ipynb`](https://nbviewer.org/github/khaloscar/pyMoove/blob/main/example.ipynb).

## Development

To work on the source code locally, clone the repository and install it in editable mode:

```bash
git clone https://github.com/khaloscar/pyMoove.git
cd pyMoove
python -m venv .venv
```

Activate the virtual environment, then run:

```bash
python -m pip install -e .
```

Editable installation makes changes in `src/pyMoove/` available without reinstalling the package.

## Related project: moo4feed

This project builds on data and concepts related to the [moo4feed R package](https://github.com/skysheng7/moo4feed), developed at the University of British Columbia. moo4feed provides tools for extracting feeding and drinking data collected from livestock farming systems.

- [moo4feed website](https://www.skysheng.io/moo4feed/)
- [moo4feed tutorials](https://www.skysheng.io/moo4feed/articles/index.html)
