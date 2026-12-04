from pathlib import Path
import matplotlib.pyplot as plt

from pyMoove import io, plotting, calculations
from zone_info import get_zone_info


# Paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = DATA_DIR / "barnlayout"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Plot settings
SHOW_ELLIPSE = False
SHOW_PLOT = True
DPI = 300

plt.rcParams.update({
    'figure.titlesize': 18,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 9,
    'legend.title_fontsize': 10
})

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

# Generate farm layout with feeding bin positions
fig, ax = plotting.plot_bins(
    zones=zones,
    bin_statistics=bin_statistics,
    show_ellipse=SHOW_ELLIPSE,
    show=False,
)

# Customize bin markers
for collection in ax.collections:
    collection.set_sizes([300])
    collection.set_facecolor("red")
    collection.set_edgecolor("black")
    collection.set_linewidth(1.5)
    collection.set_alpha(1.0)

# Remove individual bin entries from the legend
handles, labels = ax.get_legend_handles_labels()

entries = [
    (h, l) for h, l in zip(handles, labels)
    if not l.startswith("Bin ")
]

if entries:
    ax.legend(*zip(*entries), loc="upper right")

ax.set_title("Farm layout with estimated feeding bin positions")
ax.set_xlim(right=225)
ax.set_title("")
ax.get_legend().remove()

# Save figure
filepath = OUTPUT_DIR / "barn_layout_with_bins.png"

fig.savefig(
    filepath,
    dpi=DPI,
    bbox_inches="tight",
)

print(f"Figure saved to: {filepath}")

if SHOW_PLOT:
    plt.show()

plt.close(fig)
