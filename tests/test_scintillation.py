"""Tests for the predicted scintillation noise."""

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quoits.photometry_analysis import scintillation_noise  # noqa: E402

PARANAL = dict(altitude=2440.0, C_Y=1.56, H=8000.0)


def test_matches_equation_7_worked_by_hand():
    # 1 m telescope, 10 s, zenith, sea level, C_Y = 1: variance 1e-5 / 10.
    noise = scintillation_noise(1.0, 10.0, 1.0, altitude=0.0, C_Y=1.0, H=8000.0)
    assert noise == pytest.approx(1e-3)


def test_a_larger_telescope_scintillates_less():
    """The exponent on the diameter once had the wrong sign."""
    one = scintillation_noise(1.0, 30.0, 1.2, **PARANAL)
    int_wfc = scintillation_noise(2.5, 30.0, 1.2, **PARANAL)
    assert int_wfc / one == pytest.approx(2.5 ** (-2 / 3))


def test_scaling_with_exposure_airmass_and_altitude():
    base = scintillation_noise(1.0, 30.0, 1.0, **PARANAL)
    assert scintillation_noise(1.0, 120.0, 1.0, **PARANAL) == pytest.approx(base / 2)
    assert scintillation_noise(1.0, 30.0, 2.0, **PARANAL) == pytest.approx(base * 2 ** 1.5)
    higher = dict(PARANAL, altitude=2440.0 + 8000.0)
    assert scintillation_noise(1.0, 30.0, 1.0, **higher) == pytest.approx(base / np.e)
