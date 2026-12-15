# What it writes

Everything from a run is in `bandersnatch_runs/{INSTRUMENT}_{YYYYMMDD}/`:

```text
MYCAMERA_20260314/
├── calib/                          master calibrations, and the lists of images
├── logs/                           the log, and copies of the files used
└── MyStar/                         one folder for each target
    ├── frames.fits                 one row for each image
    ├── centroiding/
    │   ├── centroids.fits          where the stars were
    │   ├── poststamps_0.fits       cutouts of star 0 from every image
    │   └── plots/
    └── photometry/
        ├── photometry_aper8.fits   measurements, one file for each radius
        ├── differential_summary.txt
        ├── precision_metrics.fits
        └── plots/
```

Star 0 is always the target.

## The light curve

`photometry_aper{N}.fits` has one row for each image that was kept. To read it:

```python
from astropy.table import Table

lc = Table.read("photometry_aper8.fits")
lc["BJD"], lc["diff_flux"], lc["diff_flux_err"]
```

| Column | What it is |
|---|---|
| `BJD` | BJD (TDB) at the middle of the exposure |
| `File` | the image |
| `diff_flux`, `diff_flux_err` | the target divided by the comparison stars, with a median of 1 |
| `flux`, `flux_err` | each star's light, in electrons |
| `flux_norm`, `flux_norm_err` | the same, divided by each star's median |
| `sky`, `sky_err` | sky per pixel near each star, in electrons |
| `good_star_mask` | which comparison stars were used |
| `outlier_flag` | which stars were outliers in this image, as a bitmask |
| `n_bad_pixels_in_aperture` | bad pixels inside each star's aperture |

## Choosing an aperture

`differential_summary.txt` has a row for each radius:

| Column | What it is |
|---|---|
| `Diff_flux_std_dev` | the scatter of the whole light curve, including any transit |
| `N_frames_used` | how many images were kept |
| `sigma_scint_value` | the predicted scintillation noise of one exposure, as a fraction of the star's light |

Below that is a section for each star, with the predicted noise (`sigma_prec`), the sky
level and the measured scatter over 10-minute windows (`sigma_obs_10min`). That last
one is the better guide when the light curve has a transit in it, because a transit
adds to the overall scatter. `precision_metrics.fits` has the same numbers as a table.

## The plots

In `photometry/plots/`:

| File | What it shows |
|---|---|
| `diff_flux_aper{N}.png` | the light curve |
| `flux_aper{N}_all_stars.png` | every star's light |
| `flux_norm_aper{N}_star_{M}.png` | one star's light, divided by its median |
| `sky_all_stars.png` | the sky |

In `centroiding/plots/` there is a plot for each star of each of these:

| Name | What it is |
|---|---|
| `xc`, `yc` | position |
| `x_width`, `y_width` | width |
| `x_bright`, `y_bright`, `val_bright` | position and value of the brightest pixel |
| `n_pixels_above` | pixels brighter than `flux_above_value` |
| `sig3_pixels`, `sig5_pixels`, `sig10_pixels` | pixels that far above the sky |

`centroids.fits` has the same quantities as a table, with the time and airmass of each
image.

## Image by image

`frames.fits` records the time, exposure, airmass, altitude and filter of each image,
and the overscan level and fringe scale if those steps were used.
