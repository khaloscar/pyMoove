# Consistent Matplotlib Styles

Two style templates for consistent visualizations:
- `report.mplstyle` — figures for the project report.
- `poster.mplstyle` — figures for the project poster.

## Usage

Load the desired style before generating figures:

```python
plt.style.use("plotStyles/report.mplstyle")
```

or

```python
plt.style.use("plotStyles/poster.mplstyle")
```

Paths are relative to the current working directory.

### Example

```python
import matplotlib.pyplot as plt

plt.style.use("styles/report.mplstyle")

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(x, y, label="Distance")
ax.set_xlabel("Time [s]")
ax.set_ylabel("Distance [m]")
ax.legend()

fig.savefig("distance.png")
plt.show()
```

## Export

Figures can be saved as PNG or PDF:

```python
fig.savefig("distance.png")
fig.savefig("distance.pdf")
```

PDF is preferred for the report and poster, as vector graphics
retain their quality when scaled.

## General Guidelines

- Avoid redundant figure titles in the report.
- Include units in axis labels where applicable.
- Use consistent colours and terminology across figures.
- Use consistent axis limits when comparing results.
- Avoid hardcoded formatting that overrides the selected style.
