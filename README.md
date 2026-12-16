<img src="https://raw.githubusercontent.com/mhooton/quoits/main/docs/images/logo.png" align="right" width="170" alt="The quoits logo: two ring-shaped stars, one landed round a peg and one falling on to it">

# quoits

[![PyPI](https://img.shields.io/pypi/v/quoits)](https://pypi.org/project/quoits/)
[![Tests](https://github.com/mhooton/quoits/actions/workflows/tests.yml/badge.svg)](https://github.com/mhooton/quoits/actions/workflows/tests.yml)
[![Documentation](https://readthedocs.org/projects/quoits/badge/?version=latest)](https://quoits.readthedocs.io)

Turns a night of telescope images into light curves of a star and its comparison
stars: calibration, centroiding, aperture photometry and diagnostic plots. It was
written for exoplanet transits and works with any camera you can describe in a
short YAML file.

The name, said "koits", is the game of throwing rings to land around a peg. Until
December 2026 it was called bandersnatch.

![Left: a synthetic image of four defocused, ring-shaped stars with their apertures drawn. Right: the resulting light curve, with a transit 1.2 per cent deep.](https://raw.githubusercontent.com/mhooton/quoits/main/docs/images/example_night.png)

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
[How it follows your stars](https://quoits.readthedocs.io/en/latest/centroiding.html) has the details.

## Quick start

You need Python 3.11 or later, on macOS or Linux.

```bash
pip install quoits
```

Make a small synthetic night, then process it:

```bash
quoits example ~/quoits_example
quoits run ~/quoits_example/quoits_runs/configs/20240115.yaml
```

The run takes well under a minute. The light curves are the `diff_flux_aper*.png`
files in
`~/quoits_example/quoits_runs/EXAMPLE_20240115/ExampleStar/photometry/plots/`,
one for each aperture radius, and show a transit like the one above.

## Using your own images

You need three short files: one for the camera, one for the stars and one for the
night. [Using your own images](https://quoits.readthedocs.io/en/latest/your_images.html) goes through them.

Camera files are included for the Isaac Newton Telescope's Wide Field Camera, the Las
Cumbres Observatory 1 m telescopes, and two SPECULOOS cameras. Any other takes
[one file and no code](https://quoits.readthedocs.io/en/latest/cameras.html). Images that your observatory has already
calibrated work too.

## Documentation

The full documentation is at [quoits.readthedocs.io](https://quoits.readthedocs.io).

| Page | What it covers |
|---|---|
| [Quick start](https://quoits.readthedocs.io/en/latest/quick_start.html) | installing it and trying it on a synthetic night |
| [Using your own images](https://quoits.readthedocs.io/en/latest/your_images.html) | where to put them, and the three files |
| [How it follows your stars](https://quoits.readthedocs.io/en/latest/centroiding.html) | the method, and when it can fail |
| [Describing a camera](https://quoits.readthedocs.io/en/latest/cameras.html) | every camera setting |
| [Settings for a night](https://quoits.readthedocs.io/en/latest/settings.html) | the night's file, star positions, borrowed calibrations |
| [Running it](https://quoits.readthedocs.io/en/latest/running.html) | running it again, command-line options, many nights |
| [What each stage does](https://quoits.readthedocs.io/en/latest/stages.html) | from sorting the images to the noise estimates |
| [What it writes](https://quoits.readthedocs.io/en/latest/outputs.html) | tables, plots and choosing an aperture |
| [Plotting and exporting](https://quoits.readthedocs.io/en/latest/tools.html) | light curve plots and juliet files |
| [When something goes wrong](https://quoits.readthedocs.io/en/latest/troubleshooting.html) | error messages and noisy light curves |

## Contributing

Questions, mistakes and ideas are welcome as [issues](https://github.com/mhooton/quoits/issues).
[CONTRIBUTING.md](https://github.com/mhooton/quoits/blob/main/CONTRIBUTING.md) says how to set up a copy to work on.

## Citing

If you use quoits in your research, please cite it. *Cite this repository*, on the
right of its [GitHub page](https://github.com/mhooton/quoits), gives the reference in
BibTeX and APA. Please give the version you used too, which `quoits --version` prints.

## Licence and credits

quoits is free to use and adapt under the [BSD 3-clause licence](https://github.com/mhooton/quoits/blob/main/LICENSE).
Its photometry follows the IDL Astronomy User's Library, and its file sorting began
in the NGTS and SPECULOOS pipelines; [CREDITS.md](https://github.com/mhooton/quoits/blob/main/CREDITS.md) has the details.
