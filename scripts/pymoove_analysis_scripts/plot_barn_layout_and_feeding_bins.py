from pathlib import Path
from itertools import product
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from pyMoove import io, plotting, calculations
from scripts.zone_info import get_zone_info

# Paths
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = DATA_DIR / "barnlayout"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# GLOBAL SETTINGS
# ============================================================

FIGURE_PROFILE = "poster"   # "report" or "poster"

SHOW_ELLIPSE = False
SHOW_PLOT = True
DPI = 300
CROP_X_MAX = 230

REGION_Y_PAD = 1.0
REGIONS = [
    ("A", 179, 205.37),
    ("B", 205.37, 220),
    ("C", 220, 230),
]

PROFILE_SETTINGS = {
    "report": {
        "mplstyle": ROOT_DIR / "plotStyles" / "report.mplstyle",
        "show_legend": True,
        "hide_axes": False,
        "hide_bin_labels": False,
        "bin_color": "red",
        "bin_edgecolor": "black",
        "bin_size": 300,
        "bin_linewidth": 1.5,
        "region_linestyle": "--",
        "region_linewidth": 1.5,
        "region_label_size": 20,
        "filename_suffix": "_STYLE_REPORT",
    },
    "poster": {
        "mplstyle": ROOT_DIR / "plotStyles" / "poster.mplstyle",
        "show_legend": False,
        "hide_axes": True,
        "hide_bin_labels": True,
        "bin_color": "#0072B2",
        "bin_edgecolor": "black",
        "bin_size": 300,
        "bin_linewidth": 1.5,
        "region_linestyle": "-",
        "region_linewidth": 2.0,
        "region_label_size": 22,
        "filename_suffix": "_STYLE_POSTER",
    },
}

SETTINGS = PROFILE_SETTINGS[FIGURE_PROFILE]
plt.style.use(SETTINGS["mplstyle"])

# Load and process farm zones
zones = get_zone_info(DATA_DIR / "zone_info.csv")

# Load or compute feeding bin statistics
bin_stats_path = DATA_DIR / "bin_position_stats.parquet"

if bin_stats_path.exists():
    bin_statistics = io.load_bin_stats_parquet(bin_stats_path)
else:
    data = io.load_processed_dataset(DATA_DIR)

    bins = sorted(data["feeding"]["bin"].dropna().unique())

    bin_statistics = calculations.calculate_bin_position_statistics(
        data,
        bins=bins,
        outlier_confidence=0.9999,
    )


def add_region_boxes(ax, regions, y_pad=0.0):
    """Add labeled outline boxes highlighting spatial regions."""

    ymin, ymax = ax.get_ylim()
    y0 = ymin + y_pad
    height = (ymax - ymin) - 2 * y_pad

    for label, x0, x1 in regions:
        width = x1 - x0

        rect = Rectangle(
            (x0, y0),
            width,
            height,
            fill=False,
            edgecolor="black",
            linewidth=SETTINGS["region_linewidth"],
            linestyle=SETTINGS["region_linestyle"],
            zorder=10,
        )
        ax.add_patch(rect)

        ax.text(
            x0 + width / 2,
            y0 + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=SETTINGS["region_label_size"],
            fontweight="bold",
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.7,
                pad=2,
            ),
            zorder=11,
        )


def generate_layout_plot(
    show_bins=True,
    cropped=False,
    show_regions=False,
):
    """Generate and save a barn layout figure."""

    fig, ax = plotting.plot_bins(
        zones=zones,
        bin_statistics=bin_statistics,
        show_ellipse=SHOW_ELLIPSE and show_bins,
        show=False,
    )

    # --------------------------------------------------------
    # Feeding bin markers / labels
    # --------------------------------------------------------
    if show_bins:
        for collection in ax.collections:
            collection.set_sizes([SETTINGS["bin_size"]])
            collection.set_facecolor(SETTINGS["bin_color"])
            collection.set_edgecolor(SETTINGS["bin_edgecolor"])
            collection.set_linewidth(SETTINGS["bin_linewidth"])
            collection.set_alpha(1.0)

        if SETTINGS["hide_bin_labels"]:
            for text in list(ax.texts):
                text.remove()

    else:
        for collection in ax.collections:
            collection.set_visible(False)

        for text in list(ax.texts):
            text.remove()

    # --------------------------------------------------------
    # View settings
    # --------------------------------------------------------
    if cropped:
        ax.set_xlim(right=CROP_X_MAX)

    ax.set_title("")

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()

    if SETTINGS["show_legend"]:
        handles, labels = ax.get_legend_handles_labels()

        entries = [
            (h, l)
            for h, l in zip(handles, labels)
            if not l.startswith("Bin ")
        ]

        if entries:
            ax.legend(
                *zip(*entries),
                loc="upper right",
                frameon=True,
                framealpha=1.0,
                facecolor="white",
                edgecolor="black",
            )

    # --------------------------------------------------------
    # Region boxes
    # --------------------------------------------------------
    if show_regions:
        add_region_boxes(
            ax,
            REGIONS,
            y_pad=REGION_Y_PAD,
        )

    # --------------------------------------------------------
    # Poster/report specific axes handling
    # --------------------------------------------------------
    if SETTINGS["hide_axes"]:
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(
            left=False,
            bottom=False,
            labelleft=False,
            labelbottom=False,
        )

    # --------------------------------------------------------
    # Filename
    # --------------------------------------------------------
    view_suffix = "cropped" if cropped else "full"
    bin_suffix = "_with_bins" if show_bins else ""
    region_suffix = (
        "_with_region_lines"
        if show_regions
        else "_no_region_lines"
    )

    filename = (
        f"barn_layout_{view_suffix}"
        f"{bin_suffix}"
        f"{region_suffix}"
        f"{SETTINGS['filename_suffix']}.png"
    )

    filepath = OUTPUT_DIR / filename

    fig.savefig(
        filepath,
        dpi=DPI,
        bbox_inches="tight",
    )

    print(f"Figure saved to: {filepath}")

    if not SHOW_PLOT:
        plt.close(fig)

    return fig


# Generate all eight combinations
for cropped, show_bins, show_regions in product(
    [False, True],
    repeat=3,
):
    generate_layout_plot(
        show_bins=show_bins,
        cropped=cropped,
        show_regions=show_regions,
    )

if SHOW_PLOT:
    plt.show()

plt.close("all")
