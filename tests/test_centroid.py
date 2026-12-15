"""Tests for the centroiding of focused and defocused stars."""

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quoits.centroid import centroid_loop  # noqa: E402

NY, NX = 160, 160
STARS = np.array([[50.0, 52.0], [110.0, 105.0]])   # true x, y before any drift


def make_image(drift=(0.0, 0.0), kind="ring", seed=1):
    """Two stars on a flat sky, as sharp images or as defocused rings."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:NY, 0:NX].astype(float)
    image = np.full((NY, NX), 100.0)
    for (x, y), flux in zip(STARS + np.array(drift), (2e5, 1e5)):
        r = np.hypot(xx - x, yy - y)
        if kind == "ring":
            psf = 1 / (1 + np.exp((r - 8.0) / 0.6)) - 1 / (1 + np.exp((r - 3.6) / 0.6))
        else:
            psf = np.exp(-r ** 2 / (2 * 1.3 ** 2))
        image += flux * psf / psf.sum()
    return rng.poisson(image) + rng.normal(0, 5.0, image.shape)


def measure(image, start, boxsize=17):
    start = np.asarray(start, dtype=float)
    out = centroid_loop(start[:, 0], start[:, 1], boxsize, 5, 5, 5, 0, 500.0,
                        image=image)
    return np.column_stack([out["xc"], out["yc"]]), out


@pytest.mark.parametrize("kind", ["sharp", "ring"])
@pytest.mark.parametrize("drift", [(0.0, 0.0), (3.4, -2.7), (-6.0, 5.0)])
def test_follows_the_drift(kind, drift):
    found, _ = measure(make_image(drift, kind), STARS)
    assert found == pytest.approx(STARS + np.array(drift), abs=0.4)


@pytest.mark.parametrize("typed", [(0.0, 0.0), (0.2, 0.98), (0.6, 0.5), (-0.4, -0.7)])
def test_decimals_in_the_typed_positions_do_not_shift_the_result(typed):
    """The decimal part used to be added to every star's position.

    Both stars are typed with the same error, so both should come back at their
    true positions whatever that error is.
    """
    found, out = measure(make_image(), STARS + np.array(typed))
    assert found == pytest.approx(STARS, abs=0.3)
    bright = np.column_stack([out["x_bright"], out["y_bright"]])
    assert bright == pytest.approx(np.round(bright))   # a pixel, so whole numbers


def test_falls_back_to_the_start_when_no_star_is_visible():
    rng = np.random.default_rng(3)
    blank = rng.normal(100.0, 5.0, (NY, NX))
    blank = np.clip(blank, 85.0, 115.0)                # nothing above 5 sigma
    start = STARS + 0.3
    found, _ = measure(blank, start)
    assert found == pytest.approx(start)
