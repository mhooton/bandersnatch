# Settings for a night

Besides the [camera file](cameras.md), each run reads the night's own file and
`targets.yaml`, both in `bandersnatch_runs/configs/`. Two more files are optional.

## The night's file

This is the one from the [quick start](quick_start.md). Start from it and change what
you need:

```{literalinclude} ../examples/configs/20240115.yaml
:language: yaml
```

Everything in it is needed except `time_bin_size` and the `logging` section, which
have defaults. These can be added:

| Setting | Section | What it does |
|---|---|---|
| `detector` | `instrument_settings` | which chip to process, for cameras with several |
| `raw_dir` | `paths` | where this night's images are, if not in the usual place |
| `skip_existing_bias`, `skip_existing_dark`, `skip_existing_flat`, `skip_existing_lists` | `calibration_params` | reuse what an earlier run made |
| `exact_apertures` | `photometry_settings` | `true` works out exactly how much of each pixel is inside the aperture; about ten times slower |
| `to_make_fringe_map` | `processing_flags` | `false` skips making the fringe map |
| `preferred_flat_filter` | `bad_pixel_correction` | which flat to use for the bad pixel map; needed if you make one |
| `save_processed_images_streaming` | top level | `true` also saves the calibrated images |

`run` is a label in the names of the files a run makes. `discard_n_first_science`
leaves out that many images from the start of each target.

The `MAD_clip` and `MAD_nlimit` settings control how outliers are rejected when
calibration images are combined: how many deviations from the median a value may be,
and how many of the highest values to leave out when measuring that deviation.

## `targets.yaml`

One file holds every target you observe:

```yaml
targets:
  MyStar:
    - start_date: "20250101"
      ra: "20:57:04.44"
      dec: "+31:39:39.6"
      all_star_positions:
        - [465, 662]           # star 0: the target
        - [523, 702]           # star 1: comparison
        - [413, 598]           # star 2: comparison
      tracking_star: 1         # counting from 0

    - start_date: "20251201"   # used from this date on
      ra: "20:57:04.44"
      dec: "+31:39:39.6"
      all_star_positions:
        - [512, 489]
        - [570, 529]
        - [460, 425]
      tracking_star: 1
```

The entry used is the latest one whose `start_date` is on or before the night. Add a
new one when the field has moved enough to bring in different comparison stars, or the
camera has been taken off and put back.

For each night, the target's position in `star0_positions` is compared with the one
here, and every star is moved by the difference.

`ra` and `dec` are needed unless the camera's times are already barycentric. Write
them in quotes as hours and degrees, or as plain numbers in degrees. Without the
quotes, YAML turns `20:57:04` into a single number.

### Which pixels

Positions are read off raw frames, before trimming,
which is what you have before a first reduction. An instrument that trims
declares `coordinates: raw` and the pipeline removes the trim offset once, at
config load, logging the conversion on every run:

```
KELT16 star 0: raw (263.0, 1924.6) -> trimmed (210.0, 1924.6), offset (-53, -0)
```

Everything downstream, including `centroids.fits`, the photometry tables and the
diagnostic plots, is in trimmed coordinates. Processed frames carry `LTV1` and
`LTV2`, so DS9 reports raw coordinates in its *physical* readout and a raw frame
and a processed frame can be compared position for position.

Note that bandersnatch positions are numpy 0-based while DS9 displays 1-based
FITS coordinates, so a position read from DS9 needs 1 subtracted from each axis.

## Borrowing flats from another night

If there are too few flats, bandersnatch looks through the 30 nights before, and then
in `master_flats.yaml`:

```yaml
filters:
  r:
    - start_date: "20250101"
      path: "/path/to/topdir/bandersnatch_runs/MYCAMERA_20250115/calib/1_master_flat_r.fits"
    - start_date: "20250501"
      path: "/path/to/topdir/bandersnatch_runs/MYCAMERA_20250515/calib/1_master_flat_r.fits"
```

The dates work as they do in `targets.yaml`. To use these even when the night has its
own flats, set `force_backup_flats: true` under `calibration_params`.

You can also name files directly, under `calibration_params`:

```yaml
calibration_params:
  backup_master_bias: "/path/to/master_bias.fits"
  backup_master_dark: "/path/to/master_dark.fits"
  backup_master_flats:
    r: "/path/to/master_flat_r.fits"
```

## Borrowing fringe maps

`fringe_maps.yaml` lets one fringe map serve a whole observing run, or a night with too few
dithered blank-sky frames borrow one. The pattern is fixed by the CCD and only
its amplitude varies, which the per-frame scale factor handles. Keyed by filter
and then detector, because a fringe map belongs to one chip as much as to one
filter.

```yaml
maps:
  z:                              # filter
    CCD4:                         # detector; 'default' for single-detector instruments
      - start_date: "20170801"
        path: "/path/to/topdir/bandersnatch_runs/WFC_20170805/calib/1_fringe_map_z.fits"
      - start_date: "20200101"
        path: "/path/to/topdir/bandersnatch_runs/WFC_20200118/calib/1_fringe_map_z.fits"
```

The entry used is the one with the latest `start_date` at or before the
observation date, the same rule as `master_flats.yaml`.

Resolution order for the fringe map:

1. `calibration_params.force_backup_fringe_map: true` forces the config lookup.
2. Otherwise build from this night's fringe frames.
3. Otherwise `fringe_maps.yaml` for this filter, detector and date.
4. Otherwise `calibration_params.backup_fringe_maps: {z: "/path"}`.
5. Otherwise an error naming the filter, detector and date.

Every map records `INSTRUME`, `DETECTOR`, `FILTER`, `NFRAMES` and `TRIMSEC` in
its header, and these are checked on load. A map built for a different chip or
filter is refused rather than applied: it would produce a plausible-looking but
wrong correction.
