"""
Simply load/save data, assumption is that the structure of data after cleaning/modification from AniSpace/moo4r retains initial structure

Modularized and generalized workflow
"""
from datetime import datetime
import gzip
import json
from pathlib import Path
import re
from typing import TypedDict

import pandas as pd
import pyMoove.preprocessing as moovePreprocess
import pyMoove.validation as mooveValidate

"""Full dataset type, for LSP support"""
class datasetFull(TypedDict):
    positions: pd.DataFrame
    feeding: pd.DataFrame
    replacements: pd.DataFrame


#################################################################################
## Saving DataFrames functionality
#################################################################################

def save_dataframe_to_parquet(df: pd.DataFrame, filePath: str | Path)->None:
    """Save any DataFrame to parquet, is no different from .to_parquet() as of now"""

    df.to_parquet(path=filePath)

#################################################################################
## Processed data loading
#################################################################################


def load_positions_parquet(filePath: str | Path)->pd.DataFrame:
    """Load processed position data from parquet file into panda Dataframe
    filePath: Path to file str or Path"""

    dataset = pd.read_parquet(filePath).rename(
        columns=mooveValidate.POSITION_COLUMN_MAPPING
    )

    # Consistent type format for IDs
    dataset["cow_id"] = dataset["cow_id"].astype("string")
    dataset["anispace_id"] = dataset["anispace_id"].astype("string")

    # Consistent time format to UTC
    dataset["timestamp"] = dataset["timestamp"].dt.tz_convert("UTC")

    return dataset

def load_bin_stats_parquet(filePath: str | pd.DataFrame)->pd.DataFrame:
    """Load pre-computed feed-bin position statistics parquet."""
    return pd.read_parquet(filePath)


def load_replacements_parquet(filePath: str | Path)->pd.DataFrame:
    """Load processed replacements data from parquet file into panda Dataframe
    filePath: Path to file str or Path"""

    dataset = pd.read_parquet(filePath).rename(
        columns=mooveValidate.REPLACEMENT_COLUMN_MAPPING
    )

    # Consistent type format for IDs
    dataset["actor_cow_id"] = dataset["actor_cow_id"].astype("string")
    dataset["reactor_cow_id"] = dataset["reactor_cow_id"].astype("string")

    # Consistent time format to UTC
    dataset["timestamp"] = dataset["timestamp"].dt.tz_convert("UTC")

    # Assign ID's to replacement events:
    if "repl_id" not in dataset.columns:
        dataset = moovePreprocess.assign_replacement_id(dataset)

    mooveValidate.check_replacement_ids(dataset)

    return dataset


def load_feeding_parquet(filePath: str | Path)->pd.DataFrame:
    """Load feeding parquet"""

    dataset = pd.read_parquet(filePath).rename(
        columns=mooveValidate.FEEDING_COLUMN_MAPPING
    )

    dataset["cow_id"] = dataset["cow_id"].astype("string")

    date = pd.to_datetime(
        Path(filePath).stem.split("_")[-1],
        format="%y%m%d"
    ).strftime("%Y-%m-%d")

    # Combine date with feeding start time and convert to UTC
    dataset["start_time"] = (
        pd.to_datetime(date + " " + dataset["start_time"].astype(str))
        .dt.tz_localize("Europe/Stockholm")
        .dt.tz_convert("UTC")
    )

    # Calculate end time using visit duration (handles midnight crossing)
    dataset["end_time"] = (
        dataset["start_time"]
        + pd.to_timedelta(dataset["duration"], unit="s")
    )
    return dataset


def _processed_dataset_paths(
    folder: Path,
    date: str | None,
) -> tuple[Path, Path, Path]:
    positions_path = folder / "rtls_cleaned_anispace.parquet"

    if date is not None:
        if not re.fullmatch(r"\d{8}", date):
            raise ValueError("date must use YYYYMMDD format, for example '20251010'")
        try:
            parsed_date = datetime.strptime(date, "%Y%m%d")
        except ValueError as exc:
            raise ValueError(
                f"date is not a valid calendar date: {date!r}"
            ) from exc

        feed_date = parsed_date.strftime("%y%m%d")
        feeding_path = folder / f"Feed_{feed_date}.parquet"
        replacements_path = folder / f"feed_replacements_{date}.parquet"
    else:
        feeding_files = sorted(folder.glob("Feed_*.parquet"))
        replacements_files = sorted(folder.glob("feed_replacements_*.parquet"))

        if len(feeding_files) != 1 or len(replacements_files) != 1:
            raise ValueError(
                "Could not choose one processed dataset automatically. "
                "Pass date='YYYYMMDD' when multiple or missing Feed_*.parquet "
                "or feed_replacements_*.parquet files are present."
            )

        feeding_path = feeding_files[0]
        replacements_path = replacements_files[0]
        feed_match = re.fullmatch(r"Feed_(\d{6})", feeding_path.stem)
        replacements_match = re.fullmatch(
            r"feed_replacements_(\d{8})",
            replacements_path.stem,
        )
        if feed_match is None or replacements_match is None:
            raise ValueError(
                "Processed filenames must use Feed_YYMMDD.parquet and "
                "feed_replacements_YYYYMMDD.parquet."
            )

        feed_date = datetime.strptime(feed_match.group(1), "%y%m%d").strftime("%Y%m%d")
        if feed_date != replacements_match.group(1):
            raise ValueError(
                "The feeding and replacement files have different dates: "
                f"{feeding_path.name} and {replacements_path.name}."
            )

    required_paths = (positions_path, feeding_path, replacements_path)
    missing_paths = [path for path in required_paths if not path.is_file()]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Required processed data file(s) not found: {missing}")

    return required_paths


def load_processed_dataset(
    dataFolderPath: str | Path,
    date: str | None = None,
) -> datasetFull:
    """
    Load preprocessed positioning, feeding and replacement data.

    Loads the parquet files generated by AniSpace and moo4feed preprocessing scripts.

    Params:
    ---------
    dataFolderPath: str or Path
        Directory where the data is located
    date: str, optional
        Dataset date in ``YYYYMMDD`` format. If omitted, the directory must
        contain exactly one matching feeding/replacement file pair.

    Returns
    ---------
    dict[str, pd.DataFrame]
        Python dictionary containing three datasets:
            - "positions": AniSpace cleaned and interpolated RTLS position data
            - "feeding": Feeding visits records
            - "replacements": moo4feed Detected replacement events
    """

    folder = Path(dataFolderPath)
    positions_path, feeding_path, replacements_path = _processed_dataset_paths(
        folder,
        date,
    )
    dataset = {
        "positions": load_positions_parquet(positions_path),
        "feeding": load_feeding_parquet(feeding_path),
        "replacements": load_replacements_parquet(replacements_path),
    }

    print(f"\nLoaded dataset in folder: {folder}")
    tot_mb = 0;
    for name, df in dataset.items():
        mem_mb = df.memory_usage(deep=True).sum() / 1024**2
        tot_mb += mem_mb

        print(
            f"  {name} "
                f"Memory: {mem_mb:.2f} MiB"
        )
    print(f"Total memory: {tot_mb:.2f} MiB\n")

    return dataset


def load_bin_interactions_parquet(filePath: str | Path) -> pd.DataFrame:

    df = pd.read_parquet(filePath).rename(
        columns=mooveValidate.REPLACEMENT_COLUMN_MAPPING
    )

    df = df.astype({
        "repl_id": "string",
        "reactor_cow_id": "string",
        "actor_cow_id": "string",
        "bin": "int32",
        "bout_interval": "float64",
    })

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    mooveValidate.check_replacement_dataframe_structure(df)

    return df


#################################################################################
## Raw Loading of data
#################################################################################


def _raw_dataset_paths(
    folder: Path,
    date: str | None,
) -> tuple[Path, Path, Path, Path]:

    if date is None:
        rtls_folders = sorted(
            path for path in folder.glob("RTLS *") if path.is_dir()
        )

        if len(rtls_folders) != 1:
            raise ValueError(
                "Could not choose one raw dataset automatically. "
                "Pass date='YYYYMMDD' to select a dataset."
            )

        match = re.fullmatch(r"RTLS (\d{8})", rtls_folders[0].name)
        if match is None:
            raise ValueError("RTLS folder must use RTLS YYYYMMDD.")

        date = match.group(1)

    if not re.fullmatch(r"\d{8}", date):
        raise ValueError("date must use YYYYMMDD format, for example '20251010'")

    try:
        datetime.strptime(date, "%Y%m%d")
    except ValueError as exc:
        raise ValueError(f"date is not a valid calendar date: {date!r}") from exc

    positions_path = folder / f"RTLS {date}"
    mapping_path = folder / f"Delpro taggar {date}.xlsx"
    feeding_path = folder / f"Utfodring {date}.xlsx"
    zones_path = folder / "zone_info.csv"

    if not positions_path.is_dir():
        raise NotADirectoryError(f"RTLS folder not found: {positions_path}")

    required_files = (mapping_path, feeding_path, zones_path)
    missing_paths = [path for path in required_files if not path.is_file()]

    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Required raw data file(s) not found: {missing}")

    return positions_path, mapping_path, feeding_path, zones_path


def load_raw_positions_file(filePath: str | Path) -> pd.DataFrame:
    """
    Load a compressed Pozyx JSON file into a DataFrame
    Assumption: 
        Handles the coordinates subdictionary explicitly, 
        other nested dictionaries are not handled. Reconsider apporach if this changes.
        This approach is about 4x faster than using pd.json_normalize() directly.
        Additional nested dictionaries are therefore preserved and not flattened.
    """

    with gzip.open(filePath, "rt", encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    coords = pd.DataFrame(df.pop("coordinates").tolist())
    coords = coords.add_prefix("coordinates.")

    return pd.concat([df, coords], axis=1)


def load_raw_positions_folder(folderPath: str | Path)->pd.DataFrame:
    """Loads all .gz file from a folder
    Assumption: The folder is not empty and contains at least one json.gz"""

    folder = Path(folderPath)

    pandaDataFrames = [
        load_raw_positions_file(filePath=filePath)
        for filePath in sorted(folder.glob("*.json.gz"))
    ]

    fullFrame = pd.concat(pandaDataFrames, ignore_index=True)

    return fullFrame


def load_raw_delpro_tag_mapping(filePath: str | Path)->pd.DataFrame:
    """Loads xlsx file for delpro tags mapping"""
    return pd.read_excel(filePath)


def load_raw_feeding_bin_visits(filePath: str | Path)->pd.DataFrame:
    """Loads feeding bin visits data
    sheet_name="Per visit", since the excel sheet comes in two forms, per visit and per day"""
    return pd.read_excel(filePath, sheet_name="Per visit")


def load_zone_info(filePath: str | Path, sep: str =";")->pd.DataFrame:
    """
    Loads zone_info.csv file

    parameters
    --------------
    filePath: str | Path
        Path to .csv file with zone information
    sep: str
        Separator used in the .csv
    """
    return pd.read_csv(filePath, sep=sep)


def load_raw_dataset(
    dataFolderPath: str | Path,
    date: str | None = None
) -> dict[str, pd.DataFrame]:
    """Load the positioning, feeding, tag mapping and zone datasets."""

    folder = Path(dataFolderPath)

    positions_path, mapping_path, feeding_path, zones_path = (
        _raw_dataset_paths(folder, date)
    )

    dataset = {
        "positions": load_raw_positions_folder(positions_path),
        "mapping": load_raw_delpro_tag_mapping(mapping_path),
        "feeding": load_raw_feeding_bin_visits(feeding_path),
        "zones": load_zone_info(zones_path),
    }

    return dataset
