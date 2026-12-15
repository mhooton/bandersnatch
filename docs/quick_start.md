# Quick start

You need Python 3.11 or later, on macOS or Linux.

```bash
pip install quoits
```

It's best in an environment of its own. With conda, for example, run
`conda create -n quoits python=3.12` and `conda activate quoits` first.

## Make a night to practise on

```bash
quoits example ~/quoits_example
```

This makes 158 small synthetic images: bias frames, darks, flats, and three hours
on a field of four defocused stars. The target has a transit 1.2 per cent deep, and
the guiding slips by 5 pixels for a few images in the middle of it. Nothing is
downloaded.

It also writes the three files that tell quoits about the camera, the stars
and the night. They are short and commented, and worth a look:

- [`EXAMPLE.yaml`](https://github.com/mhooton/quoits/blob/main/src/quoits/example_files/EXAMPLE.yaml), the camera
- [`targets.yaml`](https://github.com/mhooton/quoits/blob/main/src/quoits/example_files/targets.yaml), the stars
- [`20240115.yaml`](https://github.com/mhooton/quoits/blob/main/src/quoits/example_files/20240115.yaml), the night

## Process it

```bash
quoits run ~/quoits_example/quoits_runs/configs/20240115.yaml
```

The run takes well under a minute. The results are in
`~/quoits_example/quoits_runs/EXAMPLE_20240115/ExampleStar/`:

- `photometry/plots/diff_flux_aper11.png` is the light curve measured through an
  aperture 11 pixels in radius. There is one for each radius from 8 to 14.
- `photometry/differential_summary.txt` compares the apertures.
- `centroiding/plots/` shows how the stars moved, including the slip.

[What it writes](outputs.md) describes the rest.

## Next

[Using your own images](your_images.md).
