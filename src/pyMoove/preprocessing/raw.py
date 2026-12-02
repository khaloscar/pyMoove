"""Prepare raw RTLS and feeding files for the analysis pipeline."""

import gzip
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd


def prepare_rtls_data(
    mapping_file: str | Path,
    rtls_dir: str | Path,
    output_path: str | Path,
) -> Path:
    """Convert raw RTLS JSON files into the table AniSpace expects.

    The tag-mapping workbook links each RTLS ``tagId`` to a cow ID. Coordinates
    are converted from millimetres to metres, and records for unmapped tags are
    omitted. The resulting Parquet file contains ``tag_id``, ``cow_id``,
    ``timestamp``, ``x`` and ``y`` columns.
    """
    mapping = pd.read_excel(mapping_file)
    required_mapping_columns = {
        "Djurnr",
        "Örontransponder för beteendeanalys",
    }
    missing_columns = required_mapping_columns.difference(mapping.columns)
    if missing_columns:
        raise ValueError(
            f"Tag-mapping workbook is missing columns: {sorted(missing_columns)}"
        )

    # Normalize both sides of the lookup to strings so Excel's numeric cells
    # match the string tag IDs read from JSON.
    mapping = mapping.dropna(subset=["Örontransponder för beteendeanalys"])
    tag_to_cow = dict(
        zip(
            mapping["Örontransponder för beteendeanalys"].astype(int).astype(str),
            mapping["Djurnr"].astype(str),
        )
    )

    rtls_folder = Path(rtls_dir)
    rtls_files = sorted(rtls_folder.glob("pozyx-tags-*.json.gz"))
    if not rtls_files:
        raise FileNotFoundError(
            f"No 'pozyx-tags-*.json.gz' files found in {rtls_folder}"
        )

    records: list[dict[str, object]] = []
    for filepath in rtls_files:
        with gzip.open(filepath, "rt", encoding="utf-8") as file:
            data = json.load(file)
        entries = data if isinstance(data, list) else [data]
        for entry in entries:
            # Skip malformed or incomplete records without discarding the
            # other valid positions in the same file.
            if not isinstance(entry, dict):
                continue
            coords = entry.get("coordinates")
            if not isinstance(coords, dict):
                continue
            try:
                tag_id = str(entry["tagId"])
                x = float(coords["x"]) / 1000.0
                y = float(coords["y"]) / 1000.0
            except (KeyError, TypeError, ValueError):
                continue
            if entry.get("timestamp") is None:
                continue

            # RTLS coordinates are stored in millimetres; the analysis uses
            # metres.
            records.append(
                {
                    "tag_id": tag_id,
                    "cow_id": tag_to_cow.get(tag_id),
                    "timestamp": entry["timestamp"],
                    "x": x,
                    "y": y,
                }
            )

    if not records:
        raise ValueError(f"No valid RTLS position records found in {rtls_folder}")

    # Keep only tags that could be linked to a cow in the mapping workbook.
    positions = pd.DataFrame.from_records(records).dropna(subset=["cow_id"])
    if positions.empty:
        raise ValueError(
            "No RTLS tag IDs matched the tag-mapping workbook; "
            "check that the mapping file is for this dataset."
        )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    positions.to_parquet(
        destination,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )
    return destination


def prepare_feeding_data(
    feeding_file: str | Path,
    mapping_file: str | Path,
    output_dir: str | Path,
    date: str,
) -> tuple[Path, Path]:
    """Convert a feeding workbook into the formats used by moo4feed and pyMoove.

    Columns are renamed to moo4feed's configured schema, non-feeding gate rows
    are removed, and each visit's end time is calculated from its duration.
    Both CSV (moo4feed input) and Parquet (pyMoove input) files are written with
    a date-derived filename. Returns the Parquet path followed by the CSV path.
    """
    if not re.fullmatch(r"\d{8}", date):
        raise ValueError("date must use YYYYMMDD format, for example '20251010'")
    try:
        parsed_date = datetime.strptime(date, "%Y%m%d")
    except ValueError as exc:
        raise ValueError(f"date is not a valid calendar date: {date!r}") from exc

    feeding = pd.read_excel(feeding_file)
    mapping = pd.read_excel(mapping_file)
    required_feeding_columns = {
        "Delpro Id",
        "Roughage consumed",
        "Duration sec",
        "Equipment Name",
        "Time",
        "Date",
        "Group",
    }
    missing_feeding_columns = required_feeding_columns.difference(feeding.columns)
    if missing_feeding_columns:
        raise ValueError(
            f"Feeding workbook is missing columns: {sorted(missing_feeding_columns)}"
        )

    required_mapping_columns = {
        "Djurnr",
        "Örontransponder för beteendeanalys",
    }
    missing_mapping_columns = required_mapping_columns.difference(mapping.columns)
    if missing_mapping_columns:
        raise ValueError(
            f"Tag-mapping workbook is missing columns: {sorted(missing_mapping_columns)}"
        )

    # Use the same cow key in both tables, then attach each cow's transponder.
    mapping = mapping.rename(
        columns={
            "Djurnr": "cow",
            "Örontransponder för beteendeanalys": "transponder",
        }
    )
    feeding = feeding.rename(
        columns={
            "Delpro Id": "cow",
            "Roughage consumed": "intake",
            "Duration sec": "duration",
            "Equipment Name": "bin",
            "Time": "start_time",
        }
    )
    feeding["cow"] = feeding["cow"].astype(str)
    mapping["cow"] = mapping["cow"].astype(str)
    feeding = feeding.drop(columns=["Date", "Group"])
    feeding = feeding.merge(mapping, on="cow", how="left")

    # moo4feed expects numeric bin IDs, so discard non-gate equipment rows and
    # turn values such as "Gate 12" into 12.
    feeding = feeding.loc[
        feeding["bin"].astype(str).str.match(r"^Gate \d+$", na=False)
    ].copy()
    feeding["bin"] = (
        feeding["bin"].str.extract(r"Gate (\d+)", expand=False).astype(int)
    )
    # Store times without a date; moo4feed applies the dataset date and time zone.
    feeding["start_time"] = pd.to_datetime(feeding["start_time"])
    feeding["duration"] = pd.to_numeric(feeding["duration"], errors="coerce")
    feeding["end_time"] = feeding["start_time"] + pd.to_timedelta(
        feeding["duration"],
        unit="s",
    )
    feeding["start_time"] = feeding["start_time"].dt.strftime("%H:%M:%S")
    feeding["end_time"] = feeding["end_time"].dt.strftime("%H:%M:%S")
    # Provide the weight columns required by the moo4feed input schema.
    feeding["start_weight"] = feeding["intake"] + 10
    feeding["end_weight"] = 10

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    feed_suffix = parsed_date.strftime("%y%m%d")
    parquet_path = destination / f"Feed_{feed_suffix}.parquet"
    csv_path = destination / f"Feed_{feed_suffix}.csv"
    feeding.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)
    feeding.to_csv(csv_path, index=False)
    return parquet_path, csv_path
