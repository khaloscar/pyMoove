import pandas as pd

#######################################################
# Assigning ID's to Replacement events and Gos-events
#######################################################


def assign_replacement_id(replacements: pd.DataFrame)->pd.DataFrame:
    """
    Assign unique ID's to replacement events
    Structure of ID:
        'REPL-YYYYMMDD-XXXXX'
        Where XXXXX is the chronological event number for that day
    """

    if "repl_id" in replacements.columns:
        raise ValueError(
            "Replacement events already have column 'repl_id' "
            "Existing ID's shold be preserved and not re-created."
        )


    sortedTime = replacements.sort_values("timestamp", kind="stable")

    dates = sortedTime["timestamp"].dt.strftime("%Y%m%d")
    event_numbers = sortedTime.groupby(dates).cumcount()
    event_numbers = event_numbers.astype(str).str.zfill(5)

    sortedTime.insert(0, "repl_id", "REPL-" + dates + "-" + event_numbers)

    return sortedTime.reset_index(drop=True)
