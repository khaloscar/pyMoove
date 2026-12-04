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

## Data preparation

The installed package includes a `pymoove preprocess` command for the current study-data format. The scripts in the repository's [`scripts/` folder](https://github.com/khaloscar/pyMoove/tree/main/scripts) are development wrappers around the package workflow. The input-column mapping and farm-specific cleaning settings are currently dataset-specific.

### Starting from raw data

For the current example workflow, place the raw files in a data directory (shown here as `data/`):

```text
data/
├── Delpro taggar 20251010.xlsx
├── RTLS 20251010/
│   └── pozyx-tags-*.json.gz
├── Utfodring 20251010.xlsx
└── zone_info.csv                 # Optional; used for farm-layout plots
```

Replace the example date consistently with the date you pass to the command. The CLI selects the exact filenames for that date, so the data directory may contain files for multiple dates. The repository's individual development wrappers instead require exactly one matching input of each type.

The scripts expect:

- **Tag mapping workbook:** columns `Djurnr` and `Örontransponder för beteendeanalys`.
- **RTLS files:** gzip-compressed JSON containing records with `tagId`, `timestamp`, and a `coordinates` object with `x` and `y` values in millimetres.
- **Feeding workbook:** columns including `Delpro Id`, `Roughage consumed`, `Duration sec`, `Equipment Name`, and `Time`. The current Python script also expects `Date` and `Group` columns to drop.
- **Zone file (optional):** a semicolon-separated `zone_info.csv` in the format read by [`scripts/zone_info.py`](https://github.com/khaloscar/pyMoove/blob/main/scripts/zone_info.py). It is only needed for farm-zone visualizations, not for the classifier workflow in the example notebook.

The preprocessing command performs these steps:

1. Maps RTLS tags to cows, then cleans and interpolates positions with AniSpace.
2. Normalizes feeding records, then runs moo4feed to create replacement-event records.
3. Calculates feed-bin position statistics for the processed data.

Install pyMoove and run the complete workflow from the directory containing `data/`:

```bash
python -m pip install pymoove
pymoove preprocess --data-dir ./data --date 20251010
```

By default, the processed Parquet files are written to `data/processed/20251010/`. The command does not overwrite an existing output directory. You can choose a different output location with `--output-dir`.

The command requires `Rscript` and the R packages AniSpace, moo4feed, arrow, data.table, ggplot2, and dplyr. These are external R dependencies and are not installed by pip.

### Starting with already-processed data

If you do not run the preprocessing scripts, provide these files in a data directory:

| File | Required columns / contents |
|---|---|
| `rtls_cleaned_anispace.parquet` | `NIDs`, `IDs`, `Time`, `x`, `y`, `Inter`, `velocity`, `datetime`. Coordinates are in metres; `datetime` must be timezone-aware. |
| `Feed_<YYMMDD>.parquet` | `cow`, `bin`, `start_time`, `end_time`, `duration`, `intake`, `transponder`, `start_weight`, `end_weight`. The loader uses the date in the filename and localizes feeding times to `Europe/Stockholm`. |
| `feed_replacements_<YYYYMMDD>.parquet` | `reactor_cow`, `bin`, `time`, `actor_cow`, `bout_interval`; `repl_id` is assigned by the loader if absent. Event times must be timezone-aware. |
| `bin_position_stats.parquet` | `bin`, `centroid_x`, `centroid_y`. Produced by the preprocessing command; coordinates are in metres. |

The date suffixes on the feeding and replacement files must refer to the same day. `load_processed_dataset(data_dir, date="YYYYMMDD")` selects that day's files; when there is exactly one feeding/replacement pair, the `date` argument can be omitted. The positions filename is fixed within each processed-data folder.

### Standardized column names

When loading processed datasets through pyMoove, legacy column names are automatically mapped to a consistent internal naming scheme. The original Parquet files remain unchanged.

| Dataset | Original column | Standardized column |
|---|---|---|
| Positions | `NIDs` | `anispace_id` |
| Positions | `IDs` | `cow_id` |
| Positions | `Time` | `relative_time_s` |
| Positions | `Inter` | `is_interpolated` |
| Positions | `datetime` | `timestamp` |
| Feeding | `cow` | `cow_id` |
| Feeding | `transponder` | `rtls_tag_id` |
| Replacements | `actor_cow` | `actor_cow_id` |
| Replacements | `reactor_cow` | `reactor_cow_id` |
| Replacements | `time` | `timestamp` |

Column mappings and expected DataFrame schemas are defined centrally in `src/pyMoove/validation.py`. Absolute timestamps are standardized to UTC.

## Quick start

The package provides tools for loading processed data, constructing feeding-displacement events, and extracting features. The data files are not included in the package; prepare them using the project's data-processing workflow first.

```python
from pyMoove import (
    build_feature_table,
    calculate_bin_position_statistics,
    load_processed_dataset,
)
from pyMoove.preprocessing import build_gos_event_table

# Point this to the directory created by `pymoove preprocess`.
data = load_processed_dataset("data/processed/20251010", date="20251010")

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

If the processed-data directory contains only one matching feeding/replacement pair, you can omit the `date` argument.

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

For notebook-based walkthroughs, see [`example.ipynb`](https://nbviewer.org/github/khaloscar/pyMoove/blob/main/examples/example.ipynb) for classifier training and evaluation, and [`analysis.ipynb`](https://nbviewer.org/github/khaloscar/pyMoove/blob/main/examples/analysis.ipynb) for exploratory event statistics and plots.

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
