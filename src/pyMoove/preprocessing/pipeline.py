"""Orchestrate raw-data preprocessing for pyMoove datasets."""

import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from importlib.resources import as_file, files
from pathlib import Path

from pyMoove.calculations import calculate_bin_position_statistics
from pyMoove.io import load_processed_dataset, save_dataframe_to_parquet

from .raw import prepare_feeding_data, prepare_rtls_data


def _validate_date(date: str) -> datetime:
    if not re.fullmatch(r"\d{8}", date):
        raise ValueError("date must use YYYYMMDD format, for example '20251010'")
    try:
        return datetime.strptime(date, "%Y%m%d")
    except ValueError as exc:
        raise ValueError(f"date is not a valid calendar date: {date!r}") from exc


def preprocess_dataset(
    data_dir: str | Path,
    date: str,
    output_dir: str | Path | None = None,
) -> Path:
    """Run the full raw-to-processed workflow for one dataset date.

    The raw workbooks and RTLS folder are selected by their date-based names.
    Intermediate files are created in a temporary ``data/`` workspace because
    the R scripts use those relative paths. The four final Parquet files are
    copied to ``<data-dir>/processed/<date>`` unless ``output_dir`` is given.
    Existing output directories are never overwritten.
    """
    parsed_date = _validate_date(date)
    input_dir = Path(data_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input data directory does not exist: {input_dir}")

    mapping_file = input_dir / f"Delpro taggar {date}.xlsx"
    rtls_dir = input_dir / f"RTLS {date}"
    feeding_file = input_dir / f"Utfodring {date}.xlsx"
    for path in (mapping_file, feeding_file):
        if not path.is_file():
            raise FileNotFoundError(f"Required raw input file not found: {path}")
    if not rtls_dir.is_dir():
        raise NotADirectoryError(f"Required RTLS input folder not found: {rtls_dir}")
    if not list(rtls_dir.glob("pozyx-tags-*.json.gz")):
        raise FileNotFoundError(
            f"No 'pozyx-tags-*.json.gz' files found in {rtls_dir}"
        )

    destination = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else input_dir / "processed" / date
    )
    if destination.exists():
        raise FileExistsError(
            f"Output directory already exists: {destination}. "
            "Choose a different --output-dir or move the existing results."
        )

    rscript = shutil.which("Rscript")
    if rscript is None:
        raise FileNotFoundError(
            "Rscript was not found. Install R and ensure Rscript is available on PATH."
        )

    with tempfile.TemporaryDirectory(prefix="pymoove-preprocess-") as temp_dir:
        workspace = Path(temp_dir)
        work_data = workspace / "data"
        work_data.mkdir()

        # Prepare the two inputs in the names and layouts expected by the R
        # scripts and by the processed-data loader.
        prepare_rtls_data(
            mapping_file,
            rtls_dir,
            work_data / "rtls_raw_combined.parquet",
        )
        prepare_feeding_data(
            feeding_file,
            mapping_file,
            work_data,
            date,
        )

        # Load the R scripts from the installed package, not from the source
        # repository, so the same command works after pip installation.
        for script_name in ("clean_rtls_anispace.R", "moo4feed.R"):
            script_resource = files("pyMoove.preprocessing").joinpath(
                "r_scripts",
                script_name,
            )
            with as_file(script_resource) as script_path:
                subprocess.run(
                    [rscript, str(script_path)],
                    cwd=workspace,
                    check=True,
                )

        # Build bin coordinates from the newly processed positions and feeding
        # visits; the example analysis notebook uses this derived file.
        dataset = load_processed_dataset(work_data, date=date)
        bins = sorted(dataset["feeding"]["bin"].dropna().astype(int).unique())
        if not bins:
            raise ValueError("No feeding bins were found in the processed feeding data.")
        bin_statistics = calculate_bin_position_statistics(dataset, bins)
        save_dataframe_to_parquet(
            bin_statistics,
            work_data / "bin_position_stats.parquet",
        )

        feed_suffix = parsed_date.strftime("%y%m%d")
        replacements_suffix = parsed_date.strftime("%Y%m%d")
        expected_names = (
            "rtls_cleaned_anispace.parquet",
            f"Feed_{feed_suffix}.parquet",
            f"feed_replacements_{replacements_suffix}.parquet",
            "bin_position_stats.parquet",
        )
        missing_outputs = [
            name for name in expected_names if not (work_data / name).is_file()
        ]
        if missing_outputs:
            raise FileNotFoundError(
                "Preprocessing did not produce expected output(s): "
                + ", ".join(missing_outputs)
            )

        # Publish only the expected user-facing outputs; keep temporary CSVs
        # and intermediate Parquet files inside the temporary workspace.
        destination.mkdir(parents=True, exist_ok=False)
        for name in expected_names:
            shutil.copy2(work_data / name, destination / name)

    return destination
