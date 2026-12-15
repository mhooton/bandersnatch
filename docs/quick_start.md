# Quick start

You need Python 3.11 or later, and conda.

```bash
git clone https://github.com/mhooton/bandersnatch
cd bandersnatch
conda env create -f environment.yml
conda activate bandersnatch
```

## Make a night to practise on

```bash
python examples/make_example_night.py ~/bandersnatch_example
```

This makes 158 small synthetic images: bias frames, darks, flats, and three hours
on a field of four defocused stars. The target has a transit 1.2 per cent deep, and
the guiding slips by 5 pixels for a few images in the middle of it. Nothing is
downloaded.

It also writes the three files that tell bandersnatch about the camera, the stars
and the night. They are short and commented, and worth a look:

- [`EXAMPLE.yaml`](https://github.com/mhooton/bandersnatch/blob/main/examples/configs/EXAMPLE.yaml), the camera
- [`targets.yaml`](https://github.com/mhooton/bandersnatch/blob/main/examples/configs/targets.yaml), the stars
- [`20240115.yaml`](https://github.com/mhooton/bandersnatch/blob/main/examples/configs/20240115.yaml), the night

## Process it

```bash
python src/run.py ~/bandersnatch_example/bandersnatch_runs/configs/20240115.yaml
```

The run takes well under a minute. The results are in
`~/bandersnatch_example/bandersnatch_runs/EXAMPLE_20240115/ExampleStar/`:

- `photometry/plots/diff_flux_aper11.png` is the light curve measured through an
  aperture 11 pixels in radius. There is one for each radius from 8 to 14.
- `photometry/differential_summary.txt` compares the apertures.
- `centroiding/plots/` shows how the stars moved, including the slip.

[What it writes](outputs.md) describes the rest.

## Next

[Using your own images](your_images.md).
