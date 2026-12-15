#!/usr/bin/env python3
"""Make a small synthetic night to try bandersnatch on.

The night has four defocused stars, imperfect guiding with one sudden jump,
and a transit of the target. Nothing is downloaded.

    python examples/make_example_night.py ~/bandersnatch_example

This writes the frames and the three config files a run needs, then prints the
command that processes them. The stars, the planet and the sky are invented.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
CONFIGS = HERE / "configs"

SEED = 20240115
DATE = "20240115"
NY, NX = 200, 200
BIAS, DARK_RATE, READ_NOISE, SKY = 500.0, 0.05, 5.0, 60.0
EXPTIME = 60.0                    # seconds
N_FRAMES, CADENCE = 120, 90.0     # one frame every 90 s, for three hours
MJD_START = 60324.96              # 23:02 UTC

#: x, y in the first image, and electrons per exposure. The target is first.
STARS = [(100.0, 104.0, 5.0e5), (48.0, 150.0, 8.0e5),
         (155.0, 52.0, 6.0e5), (52.0, 48.0, 5.0e5)]

#: The injected transit: depth, and times in hours from the first frame.
DEPTH, MID_TRANSIT, DURATION, INGRESS = 0.012, 1.55, 1.5, 0.2


def ring(x, y, radius=8.0, hole=3.6, edge=0.7):
    """A defocused star: a ring of light with a dark centre, total 1."""
    yy, xx = np.mgrid[0:NY, 0:NX].astype(float)
    r = np.hypot(xx - x, yy - y)
    disc = 1.0 / (1.0 + np.exp((r - radius) / edge))
    shadow = 1.0 / (1.0 + np.exp((r - hole) / edge))
    image = disc - shadow
    return image / image.sum()


def transit(hours):
    """Relative brightness of the target: a trapezium-shaped dip."""
    from_mid = abs(hours - MID_TRANSIT)
    fraction = (DURATION / 2 - from_mid) / INGRESS
    return 1.0 - DEPTH * np.clip(fraction, 0.0, 1.0)


def guiding(rng):
    """Drift of the field in pixels for every frame, starting at zero."""
    t = np.linspace(0.0, 1.0, N_FRAMES)
    x = 2.5 * t + rng.normal(0, 0.3, N_FRAMES)
    y = -3.0 * t + 1.0 * np.sin(5 * t) + rng.normal(0, 0.3, N_FRAMES)
    y[70:74] += 5.0               # a sudden jump, recovered four frames later
    x[0] = y[0] = 0.0
    return x, y


def make_night(topdir):
    """Write the frames and configs under ``topdir``; return the config path."""
    from astropy.time import Time

    topdir = Path(topdir).expanduser().resolve()
    raw = topdir / "Observations" / "EXAMPLE" / "images" / DATE
    configs = topdir / "bandersnatch_runs" / "configs"
    raw.mkdir(parents=True, exist_ok=True)
    configs.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:NY, 0:NX]
    flat = 1.0 + 0.04 * np.sin(xx / 25.0) + 0.03 * np.cos(yy / 18.0)
    flat *= rng.normal(1.0, 0.005, (NY, NX))

    def write(name, kind, obj, exptime, mjd, electrons, altitude=70.0):
        signal = rng.poisson(electrons + DARK_RATE * exptime)
        counts = BIAS + signal + rng.normal(0, READ_NOISE, (NY, NX))
        header = fits.Header()
        header["IMAGETYP"] = kind
        header["OBJECT"] = obj
        header["FILTER"] = "r"
        header["EXPTIME"] = exptime
        header["DATE-OBS"] = Time(mjd, format="mjd", scale="utc").isot
        header["MJD-OBS"] = (mjd, "UTC at the start of the exposure")
        header["ALTITUDE"] = altitude
        header["AIRMASS"] = 1.0 / np.sin(np.radians(altitude))
        data = np.clip(np.round(counts), 0, 65535).astype(np.uint16)
        fits.PrimaryHDU(data, header).writeto(raw / name, overwrite=True)

    nothing = np.zeros((NY, NX))
    for i in range(10):
        write(f"bias_{i:03d}.fits", "BIAS", "Bias", 0.0, 60324.80, nothing)
        write(f"dark_{i:03d}.fits", "DARK", "Dark", EXPTIME, 60324.81, nothing)
    for i in range(9):
        level = 25000.0 + 800.0 * i
        write(f"flat_dusk_{i:03d}.fits", "FLAT", "Flat", 4.0, 60324.84, flat * level)
        write(f"flat_dawn_{i:03d}.fits", "FLAT", "Flat", 4.0, 60325.28, flat * level)

    drift_x, drift_y = guiding(rng)
    for i in range(N_FRAMES):
        hours = i * CADENCE / 3600.0
        sky_transparency = 1.0 + 0.02 * np.sin(hours * 2.1)   # thin cloud
        image = np.full((NY, NX), SKY)
        for n, (x, y, flux) in enumerate(STARS):
            flux = flux * sky_transparency * (transit(hours) if n == 0 else 1.0)
            image += flux * ring(x + drift_x[i], y + drift_y[i])
        write(f"science_{i:03d}.fits", "LIGHT", "ExampleStar", EXPTIME,
              MJD_START + hours / 24.0, flat * image, altitude=55.0 + 8.0 * hours)

    for name in ("EXAMPLE.yaml", "targets.yaml", f"{DATE}.yaml"):
        text = (CONFIGS / name).read_text()
        (configs / name).write_text(text.replace('"TOPDIR"', f'"{topdir}"'))
    return configs / f"{DATE}.yaml"


def main():
    parser = argparse.ArgumentParser(
        description="Make a small synthetic night to try bandersnatch on.")
    parser.add_argument("topdir", help="folder to create it in, "
                                       "e.g. ~/bandersnatch_example")
    args = parser.parse_args()

    config = make_night(args.topdir)
    topdir = config.parent.parent.parent
    run_py = HERE.parent / "src" / "run.py"
    print(f"Made a night of synthetic frames in {topdir}\n")
    print("Process it with:\n")
    print(f'  python "{run_py}" "{config}"\n')
    print("The light curves will be in:\n")
    print(f"  {topdir}/bandersnatch_runs/EXAMPLE_{DATE}/ExampleStar/photometry/plots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
