import re
from pathlib import Path

from pyMoove.preprocessing.raw import prepare_feeding_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    """Find the single raw feeding dataset and prepare it for moo4feed."""
    feeding_files = sorted(DATA_DIR.glob("Utfodring *.xlsx"))
    if len(feeding_files) != 1:
        raise ValueError(
            f"Expected exactly one 'Utfodring *.xlsx' file in {DATA_DIR}; "
            f"found {len(feeding_files)}."
        )

    mapping_files = sorted(DATA_DIR.glob("Delpro taggar *.xlsx"))
    if len(mapping_files) != 1:
        raise ValueError(
            f"Expected exactly one 'Delpro taggar *.xlsx' file in {DATA_DIR}; "
            f"found {len(mapping_files)}."
        )

    feeding_file = feeding_files[0]
    # The date in the workbook name controls the date suffix on both outputs.
    date_match = re.search(r"(\d{8})$", feeding_file.stem)
    if date_match is None:
        raise ValueError(
            f"Expected the feeding filename to end with a date in YYYYMMDD format: "
            f"{feeding_file.name}"
        )

    # Reuse the same conversion code as the installed preprocessing command.
    prepare_feeding_data(
        feeding_file,
        mapping_files[0],
        DATA_DIR,
        date_match.group(1),
    )


if __name__ == "__main__":
    main()
