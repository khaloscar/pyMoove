"""Checks for the various dataframes used, can be used to ensure that the passed dataframes has the expected structure."""
import pandas as pd


######################################################################
# Required dataframe structures, centralized definitons
######################################################################


REPLACEMENT_COLUMNS = [
    "repl_id",
    "reactor_cow_id",
    "bin",
    "timestamp",
    "actor_cow_id",
    "bout_interval",
]

GOS_EVENT_COLUMNS = [
    "cow_1_id",
    "cow_2_id",
    "bin",
    "timestamps",
    "positions",
    "velocities",
]

POSITION_COLUMNS = [
    "anispace_id",
    "cow_id",
    "relative_time_s",
    "x",
    "y",
    "is_interpolated",
    "velocity",
    "timestamp",
]

FEEDING_COLUMNS = [
    "cow_id",
    "bin",
    "start_time",
    "end_time",
    "duration",
    "intake",
    "rtls_tag_id",
    "start_weight",
    "end_weight",
]

BIN_STATS_COLUMNS = [
    "bin",
    "centroid_x",
    "centroid_y",
]

REPLACEMENT_STATISTICS_COLUMNS = REPLACEMENT_COLUMNS + [
    "n_actor",
    "n_reactor",
    "n_matches",
    "cow_min_m",
    "cow_mean_m",
    "cow_max_m",
    "actor_bin_min_m",
    "actor_bin_mean_m",
    "actor_bin_max_m",
    "reactor_bin_min_m",
    "reactor_bin_mean_m",
    "reactor_bin_max_m",
]

######################################################################
# Mappings from the parquets etc to consistent naming in pyMoove
######################################################################


POSITION_COLUMN_MAPPING = {
    "NIDs": "anispace_id",
    "IDs": "cow_id",
    "Time": "relative_time_s",
    "Inter": "is_interpolated",
    "datetime": "timestamp",
}

FEEDING_COLUMN_MAPPING = {
    "cow": "cow_id",
    "transponder": "rtls_tag_id",
}

REPLACEMENT_COLUMN_MAPPING = {
    "actor_cow": "actor_cow_id",
    "reactor_cow": "reactor_cow_id",
    "time": "timestamp",
}

######################################################################
# Various functions for verifying dataframe structures
######################################################################


def _check_columns(df: pd.DataFrame, expected_columns: list[str], name: str)->None:
    """
    Verify that a given DataFrame contains at least the expected columns.
    I.e. additional columns are permitted

    Parameters
    ----------
        df: pd.DataFrame
        expected_columns: list[str]
        name: str

    Raises
    -------
        ValueError: The df does not contain all of the expected columns
        Nothing: The df contains at least all of the expected columns
    """

    missing_columns = set(expected_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Invalid {name} DataFrame.\n"
                f"Missing columns: {sorted(missing_columns)}\n"
                f"Expected columns: {expected_columns}\n"
                f"Actual columns: {df.columns.to_list()}")


def check_replacement_dataframe_structure(df: pd.DataFrame)->None:
    """Verify that a DataFrame has the expected replacement event structure"""

    _check_columns(df, REPLACEMENT_COLUMNS, "Replacements")


def check_gos_event_dataframe_structure(df: pd.DataFrame)->None:
    """Verify that a DataFrame has the expected gos-event structure"""

    _check_columns(df, GOS_EVENT_COLUMNS, "Gos-events")


def check_positions_dataframe_structure(df: pd.DataFrame)->None:
    """Verify that a DataFrame has the expected positions structure"""

    _check_columns(df, POSITION_COLUMNS, "Positions")


def check_feeding_dataframe_structure(df: pd.DataFrame) -> None:
    """Verify that a DataFrame has the expected feeding-data columns."""

    _check_columns(df, FEEDING_COLUMNS, "Feeding")


def check_bin_stats_dataframe_structure(df: pd.DataFrame) -> None:
    """Verify that a DataFrame has the expected feeding-bin statistics columns."""

    _check_columns(df, BIN_STATS_COLUMNS, "Bin statistics")


def check_replacement_statistics_dataframe_structure(df: pd.DataFrame) -> None:
    """Verify that a DataFrame has the expected replacement-statistics columns."""

    _check_columns(df, REPLACEMENT_STATISTICS_COLUMNS, "Replacement statistics")


def check_replacement_ids(replacements: pd.DataFrame)->None:
    """Verify that replacement ID's exists, that they are not null and that they are unique"""

    column = "repl_id"

    if column not in replacements.columns:
        raise ValueError(f"The {column} column is missing in dataset")

    if replacements[column].isna().any():
        raise ValueError("There are missing replacement ID's in dataset")

    if not replacements[column].is_unique:
        raise ValueError("There are non unique replacement ID's in dataset")
