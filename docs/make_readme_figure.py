"""Draw docs/images/example_night.png from a processed example night.

    python examples/make_example_night.py <folder>
    python src/run.py <folder>/bandersnatch_runs/configs/20240115.yaml
    python docs/make_readme_figure.py <folder>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.table import Table  # noqa: E402

APERTURE = 11
INK, MUTED, GRID, BLUE = "#1f1f1e", "#6b6a66", "#e6e5e0", "#2a78d6"

top = Path(sys.argv[1]).expanduser()
run = top / "bandersnatch_runs" / "EXAMPLE_20240115" / "ExampleStar"
image = fits.getdata(top / "Observations/EXAMPLE/images/20240115/science_000.fits")
centroids = Table.read(run / "centroiding" / "centroids.fits")
phot = Table.read(run / "photometry" / f"photometry_aper{APERTURE}.fits")

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (left, right) = plt.subplots(
    1, 2, figsize=(10, 4.1), width_ratios=[1, 1.75], layout="constrained")

left.imshow(image, origin="lower", cmap="gray_r",
            vmin=np.percentile(image, 5), vmax=np.percentile(image, 99.7))
for n, (x, y) in enumerate(zip(centroids["xc"][0], centroids["yc"][0])):
    left.add_patch(plt.Circle((x, y), APERTURE, fill=False, color=BLUE, lw=2))
    left.annotate("target" if n == 0 else f"comparison {n}", (x, y - APERTURE - 4),
                  ha="center", va="top", fontsize=10)
left.set(xticks=[], yticks=[])
left.set_title("First image, with the apertures", fontsize=11, loc="left")
for side in left.spines.values():
    side.set_color(GRID)

hours = (phot["BJD"] - centroids["BJD"][0]) * 24
right.plot(hours, phot["diff_flux"], "o", ms=5, color=BLUE, mec="white", mew=0.6)
right.grid(color=GRID, lw=0.8)
right.set_axisbelow(True)
right.spines[["top", "right"]].set_visible(False)
right.spines[["left", "bottom"]].set_color(GRID)
right.tick_params(length=0)
right.set(xlabel="Hours from the first image", ylabel="Relative brightness")
right.set_title("Light curve of the target (synthetic data)", fontsize=11, loc="left")

out = Path(__file__).resolve().parent / "images" / "example_night.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150, facecolor="white")
print(out)
