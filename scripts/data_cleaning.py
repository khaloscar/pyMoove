from pyMoove.preprocessing.raw import prepare_rtls_data
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    """Find the single raw RTLS dataset and delegate its conversion to pyMoove."""
    mapping_files = sorted(DATA_DIR.glob("Delpro taggar *.xlsx"))
    if len(mapping_files) != 1:
        raise ValueError(
            f"Expected exactly one 'Delpro taggar *.xlsx' file in {DATA_DIR}; "
            f"found {len(mapping_files)}."
        )

    rtls_dirs = sorted(path for path in DATA_DIR.glob("RTLS *") if path.is_dir())
    if len(rtls_dirs) != 1:
        raise ValueError(
            f"Expected exactly one 'RTLS *' folder in {DATA_DIR}; "
            f"found {len(rtls_dirs)}."
        )

    prepare_rtls_data(
        mapping_files[0],
        rtls_dirs[0],
        DATA_DIR / "rtls_raw_combined.parquet",
    )

if __name__ == "__main__":
    main()
