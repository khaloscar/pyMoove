"""Command-line interface for pyMoove."""

import argparse
import subprocess
from pathlib import Path

from pyMoove.preprocessing.pipeline import preprocess_dataset


def main() -> None:
    """Parse the command-line arguments and run the requested pyMoove command."""
    parser = argparse.ArgumentParser(prog="pymoove")
    commands = parser.add_subparsers(dest="command", required=True)

    # Keep preprocessing available as an installed command, without requiring
    # users to locate or run the repository's individual scripts.
    preprocess = commands.add_parser(
        "preprocess",
        help="Preprocess raw RTLS and feeding data for analysis.",
    )
    preprocess.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing the dated raw input files (default: ./data).",
    )
    preprocess.add_argument(
        "--date",
        required=True,
        help="Dataset date in YYYYMMDD format, for example 20251010.",
    )
    preprocess.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: <data-dir>/processed/<date>).",
    )
    args = parser.parse_args()

    try:
        # The pipeline handles raw-file validation, Python/R processing and
        # saving the final processed dataset.
        output_dir = preprocess_dataset(
            data_dir=args.data_dir,
            date=args.date,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        # Turn expected input, filesystem and R subprocess errors into a
        # concise CLI error rather than a Python traceback.
        parser.exit(1, f"pymoove: error: {exc}\n")

    # Show the output location and the loader call that uses it.
    print(f"Preprocessing complete. Files saved to: {output_dir}")
    print(
        "Load them in Python with: "
        f'load_processed_dataset("{output_dir}", date="{args.date}")'
    )


if __name__ == "__main__":
    main()
