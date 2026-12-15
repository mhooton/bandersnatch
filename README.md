# quoits

[![Tests](https://github.com/mhooton/quoits/actions/workflows/tests.yml/badge.svg)](https://github.com/mhooton/quoits/actions/workflows/tests.yml)

Turns a night of telescope images into light curves of a star and its comparison
stars: calibration, centroiding, aperture photometry and diagnostic plots. It was
written for exoplanet transits and works with any camera you can describe in a
short YAML file.

The name, said "koits", is the game of throwing rings to land around a peg. Until
December 2026 it was called bandersnatch.

![Left: a synthetic image of four defocused, ring-shaped stars with their apertures drawn. Right: the resulting light curve, with a transit 1.2 per cent deep.](docs/images/example_night.png)

## Built for defocused stars

quoits was written for time-series photometry of defocused stars, whose
images can be wide, uneven rings that are awkward to fit. Its centroiding is
deliberately simple:

- You give the x, y positions of the target and comparison stars in the first
  image. It needs no star catalogue, plate solution or star detection.
- In each image it looks in a box around one bright tracking star, finds the
  largest connected group of pixels well above the sky, and takes the middle of
  that group.
- It moves every aperture by the same amount.
- It always measures from the starting positions, so one bad image can't throw
  off the next.

Other methods may well be more precise; this one is meant to be hard to break. It
can fail if the tracking star is faint, if the field rotates, or if the star
drifts too far from where it started.
[How it follows your stars](docs/centroiding.md) has the details.

## Quick start

You need Python 3.11 or later, and conda.

```bash
git clone https://github.com/mhooton/quoits
cd quoits
conda env create -f environment.yml
conda activate quoits
```

Make a small synthetic night, then process it:

```bash
python examples/make_example_night.py ~/quoits_example
python src/run.py ~/quoits_example/quoits_runs/configs/20240115.yaml
```

The run takes well under a minute. The light curves are the `diff_flux_aper*.png`
files in
`~/quoits_example/quoits_runs/EXAMPLE_20240115/ExampleStar/photometry/plots/`,
one for each aperture radius, and show a transit like the one above.

## Using your own images

You need three short files: one for the camera, one for the stars and one for the
night. [Using your own images](docs/your_images.md) goes through them.

Camera files are included for the Isaac Newton Telescope's Wide Field Camera, the Las
Cumbres Observatory 1 m telescopes, and two SPECULOOS cameras. Any other takes
[one file and no code](docs/cameras.md). Images that your observatory has already
calibrated work too.

## Documentation

| Page | What it covers |
|---|---|
| [Quick start](docs/quick_start.md) | installing it and trying it on a synthetic night |
| [Using your own images](docs/your_images.md) | where to put them, and the three files |
| [How it follows your stars](docs/centroiding.md) | the method, and when it can fail |
| [Describing a camera](docs/cameras.md) | every camera setting |
| [Settings for a night](docs/settings.md) | the night's file, star positions, borrowed calibrations |
| [Running it](docs/running.md) | running it again, command-line options, many nights |
| [What each stage does](docs/stages.md) | from sorting the images to the noise estimates |
| [What it writes](docs/outputs.md) | tables, plots and choosing an aperture |
| [Plotting and exporting](docs/tools.md) | light curve plots and juliet files |
| [When something goes wrong](docs/troubleshooting.md) | error messages and noisy light curves |

## Contributing

Questions, mistakes and ideas are welcome as
[issues](https://github.com/mhooton/quoits/issues). If a run went wrong, include
the command, the end of the log and your three files. The
[design document](docs/instrument_abstraction.md) explains how cameras are handled in
the code.

## Licence and credits

quoits is free to use and adapt under the [BSD 3-clause licence](LICENSE).
Its photometry follows the IDL Astronomy User's Library, and its file sorting began
in the NGTS and SPECULOOS pipelines; [CREDITS.md](CREDITS.md) has the details.
