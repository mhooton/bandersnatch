# Using your own images

Choose a folder to work in. bandersnatch calls it the `topdir`. Your images and
three files go inside it:

```text
topdir/
├── Observations/
│   └── MYCAMERA/
│       └── images/
│           └── 20260314/            the night's images, calibrations included
└── bandersnatch_runs/
    └── configs/
        ├── MYCAMERA.yaml            the camera
        ├── targets.yaml             the stars
        └── 20260314.yaml            the night
```

The date is the one you gave the folder, written `YYYYMMDD`.

## 1. The camera

If yours is in this list, copy its file from
[`configs/`](https://github.com/mhooton/bandersnatch/tree/main/configs).

| File | Camera | Tried on |
|---|---|---|
| `WFC.yaml` | Isaac Newton Telescope, Wide Field Camera | a full night of raw images |
| `SINISTRO.yaml` | Las Cumbres Observatory 1 m telescopes | 15 images already calibrated by LCO |
| `SPIRIT.yaml` | SPECULOOS infrared camera | SPECULOOS observations |
| `Io_ANDOR.yaml` | SPECULOOS Andor CCD camera | SPECULOOS observations |

Otherwise, [describe your camera](cameras.md). It takes one file and no code.

## 2. The stars

Open the first image of the night and write down the x, y pixel position of your
target and of a few comparison stars. Put them in `targets.yaml`, under the name
in the images' `OBJECT` keyword with any spaces replaced by `--`:

```yaml
targets:
  MyStar:
    - start_date: "20260101"
      ra: "20:57:04.44"            # keep the quotes
      dec: "+31:39:39.6"
      all_star_positions:
        - [1024, 998]              # star 0: the target
        - [780, 1310]              # star 1: comparison
        - [1422, 615]              # star 2: comparison
      tracking_star: 1             # the star to follow, counting from 0
```

Positions count from 0. DS9 counts from 1, so subtract 1 from each number it gives
you. Being a few pixels out doesn't matter, as long as the star is well inside the
box it is looked for in.

Pick a bright, isolated star that isn't saturated as the tracking star. It can be
the target. [How it follows your stars](centroiding.md) explains why this choice
matters most.

## 3. The night

Copy
[`examples/configs/20240115.yaml`](https://github.com/mhooton/bandersnatch/blob/main/examples/configs/20240115.yaml)
and change:

- `inst` and `date`, to match your camera file and folder
- `star0_positions`, to your target's name and its position in this night's first
  image
- `boxsize`, to more than the star's radius plus the furthest you expect it to drift
- the aperture and sky sizes, to suit how large your stars are
- `topdir`, to your folder

On later nights of the same field you only need the target's new position here. The
other stars are moved by the same amount. [Settings](settings.md) covers everything
else in the file.

## 4. Run it

```bash
python src/run.py /path/to/topdir/bandersnatch_runs/configs/20260314.yaml
```

Look at the plots in `centroiding/plots/` first. If `xc_star_0.png` and
`yc_star_0.png` show smooth motion, the stars were followed. Then look at the light
curves in `photometry/plots/`.

## If your images are already calibrated

Some observatories do the bias, dark and flat corrections for you. Then set this in
the camera file:

```yaml
reduction:
  steps: []
```

and these in the night's file:

```yaml
processing_flags:
  to_make_master_bias: false
  to_make_master_dark: false
  to_make_master_flat: false
```

`SINISTRO.yaml` is an example.

## Times

Light curves are in BJD (TDB), at the middle of each exposure. Unless your headers
already give that, bandersnatch works it out from the target's `ra` and `dec` and the
observatory's position in the camera file. The run stops if either is missing,
because the times could otherwise be wrong by up to 8.3 minutes.
