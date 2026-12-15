# What each stage does

The stages run in this order. Each is switched on or off by a flag in the night's
file.

## Sorting the images

`to_make_lists`

Reads every image's header and writes lists of the bias frames, darks, flats and
science images. The [camera file](cameras.md) says how to tell them apart. Files can
be compressed.

If there aren't enough calibration images, it looks back through the 30 nights
before. A target needs at least five science images to be processed.

Flats are kept as separate evening and morning groups when there are enough.

## Master bias and dark

`to_make_master_bias`, `to_make_master_dark`

Combines the bias frames, rejecting outliers, and measures the readout noise from the
first two. Then does the same for the darks, after subtracting the bias and dividing
by the exposure time.

## Master flat

`to_make_master_flat`

Makes one flat for each filter. The evening and morning flats are corrected, combined
and normalised separately, and then combined with each other. Stars fall in different
places in the two, so they are rejected better this way.

If there are too few, it [borrows one](settings.md#borrowing-flats-from-another-night).

## Fringe map

`to_make_fringe_map`

Runs only for cameras whose recipe includes `fringe`.

It corrects each image of blank sky, subtracts its median, and combines them. The
images must be offset from one another by more than the size of a star, so that
wherever a star falls in one image there is sky in the others. Large-scale structure
is then filtered out. It needs at least three images, or
[a map from another night](settings.md#borrowing-fringe-maps).

## Calibrating the science images

`to_reduce_science_images`

Applies the camera's `reduction.steps` in order. For bias, dark and flat that is:

```text
calibrated = (raw - bias - dark × exposure time) / flat
```

Two other steps are available:

- **Overscan** measures the bias level from the overscan strip of each image. This
  matters when the level drifts through the night. The image is then trimmed to its
  illuminated part, and everything afterwards is in trimmed pixels.
- **Fringe** scales the fringe map to each image and subtracts it. The scale is fitted
  to all the star-free pixels, allowing for a gradient in the sky, and is recorded for
  each image in `frames.fits`.

## Following the stars

`to_centroid`

See [How it follows your stars](centroiding.md).

## Photometry

`to_aperture_photometry`

For each whole-number radius from `aper_min` to `aper_max`, it adds up the light
inside a circle around each star and subtracts the sky, measured in a ring from
`SKYRAD_inner` to `SKYRAD_outer`. Then:

1. It looks for outliers in each star's brightness, more than 4 standard deviations
   from a running median over `median_filter_window` images. An image is dropped if
   the target is an outlier, or if every comparison star is. Otherwise an outlying
   comparison star is replaced by the running median.
2. It tries every combination of comparison stars, and keeps the one that gives the
   smallest scatter.
3. It divides the target by the sum of those stars, scales the result to a median of 1,
   and drops any remaining outliers.

A deep or sudden event can look like an outlier. If points seem to be missing, compare
with the plots of each star's own brightness.

## Plots and noise

`to_run_analysis`

Draws the light curves, and compares the scatter in each aperture with what is
expected from photon noise, scintillation, the sky, readout and dark current.

## One pass or several

When calibration, following the stars and photometry are all switched on, each image
goes through the three in turn and only the measurements are kept. This is faster and
saves disk space. To keep the calibrated images as well, add
`save_processed_images_streaming: true` to the night's file. You don't need them to
[repeat the photometry](running.md#running-it-again).
