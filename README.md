# bandersnatch

[![Tests](https://github.com/mhooton/bandersnatch/actions/workflows/tests.yml/badge.svg)](https://github.com/mhooton/bandersnatch/actions/workflows/tests.yml)

Turns a night of telescope images into light curves of a star and its comparison
stars: calibration, centroiding, aperture photometry and diagnostic plots. It was
written for exoplanet transits and works with any camera you can describe in a
short YAML file.

![Left: a synthetic image of four defocused, ring-shaped stars with their apertures drawn. Right: the resulting light curve, with a transit 1.2 per cent deep.](docs/images/example_night.png)

## Built for defocused stars

bandersnatch was written for time-series photometry of defocused stars, whose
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
drifts too far from where it started. Set `boxsize` larger than the star's radius
plus the biggest drift you expect.

## Quick start

You need Python 3.11 or later, and conda.

```bash
git clone https://github.com/mhooton/bandersnatch
cd bandersnatch
conda env create -f environment.yml
conda activate bandersnatch
```

Make a small synthetic night, then process it:

```bash
python examples/make_example_night.py ~/bandersnatch_example
python src/run.py ~/bandersnatch_example/bandersnatch_runs/configs/20240115.yaml
```

The run takes well under a minute. The light curves are the `diff_flux_aper*.png`
files in
`~/bandersnatch_example/bandersnatch_runs/EXAMPLE_20240115/ExampleStar/photometry/plots/`,
one for each aperture radius, and show a transit like the one above.

## Using your own images

Choose a folder to work in (the `topdir`). Put the night's images in
`Observations/{INSTRUMENT}/images/{YYYYMMDD}/` inside it, and three files in
`bandersnatch_runs/configs/`:

| File | Describes | Start from |
|---|---|---|
| `{INSTRUMENT}.yaml` | the camera | one of those in [`configs/`](configs), or [the schema](#instrument-configuration) |
| `targets.yaml` | star positions and the target's coordinates | [`examples/configs/targets.yaml`](examples/configs/targets.yaml) |
| `{YYYYMMDD}.yaml` | the night, and what to run | [`examples/configs/20240115.yaml`](examples/configs/20240115.yaml) |

Camera files included:

| File | Camera | Tried on |
|---|---|---|
| [`WFC.yaml`](configs/WFC.yaml) | Isaac Newton Telescope, Wide Field Camera | a full night of raw images |
| [`SINISTRO.yaml`](configs/SINISTRO.yaml) | Las Cumbres Observatory 1 m telescopes | 15 images already calibrated by LCO |
| [`SPIRIT.yaml`](configs/SPIRIT.yaml) | SPECULOOS infrared camera | SPECULOOS observations |
| [`Io_ANDOR.yaml`](configs/Io_ANDOR.yaml) | SPECULOOS Andor CCD camera | SPECULOOS observations |

**Already-calibrated images.** If your observatory has done the bias, dark and
flat corrections, set `reduction: {steps: []}` in the camera file, and
`to_make_master_bias`, `to_make_master_dark` and `to_make_master_flat` to `false`
in the night's file. `SINISTRO.yaml` is an example.

**Times.** Light curves are in BJD (TDB) at mid-exposure. Unless your headers
already give that, bandersnatch works it out from the target's `ra` and `dec` and
the observatory's position, and stops if either is missing.

The rest of this page is the full reference.

## Features

- **Automated calibration**: Master bias, dark, and flat field creation with sigma-clipping
- **Intelligent flat field handling**: Separate dawn/dusk processing for improved star rejection
- **Simple, robust centroiding**: One tracking star, located by its connected bright pixels
- **Multi-aperture photometry**: Automated aperture optimization with differential photometry
- **Streaming processing**: Memory-efficient single-pass reduction+centroiding+photometry
- **Batch processing**: Process multiple nights with robust error handling
- **Comprehensive outputs**: Light curves, precision metrics, diagnostic plots

## Table of Contents

- [Directory Structure](#directory-structure)
- [Configuration](#configuration)
  - [Date Configuration Files](#date-configuration-files)
  - [Instrument Configuration](#instrument-configuration)
  - [Targets Configuration](#targets-configuration)
  - [Master Flats Configuration](#master-flats-configuration)
- [Usage](#usage)
  - [Single Night Processing](#single-night-processing)
  - [Batch Processing](#batch-processing)
  - [Partial Pipeline Runs](#partial-pipeline-runs)
  - [Reprocessing Stages](#reprocessing-stages)
- [Pipeline Stages](#pipeline-stages)
- [Output Structure](#output-structure)
- [Post-Processing Tools](#post-processing-tools)
- [Advanced Features](#advanced-features)
- [Troubleshooting](#troubleshooting)
- [Licence and credits](#licence-and-credits)

## Directory Structure

The pipeline expects and creates the following directory structure:
```
{topdir}/                             # Base directory (set in config)
├── Observations/                    # Raw telescope data
│   └── {INSTRUMENT}/
│       └── images/
│           └── {YYYYMMDD}/
│               ├── file001.fits
│               ├── file002.fits
│               └── ...
│
├── bandersnatch_runs/               # Pipeline outputs
│   ├── configs/                     # Configuration files
│   │   ├── {YYYYMMDD}.yaml         # Date-specific configs
│   │   ├── SPIRIT2.yaml            # Instrument config
│   │   ├── targets.yaml            # Target positions/tracking stars
│   │   ├── master_flats.yaml       # Backup flat field config
│   │   ├── zYJ.csv                 # Filter transmission
│   │   ├── SPIRIT2.csv             # Detector QE curve
│   │   └── ml_40pc.txt             # Stellar catalog
│   │
│   └── {INSTRUMENT}_{YYYYMMDD}/    # Run output directory
│       ├── calib/                   # Master calibrations
│       │   ├── {RUN}_master_bias.fits
│       │   ├── {RUN}_master_dark.fits
│       │   ├── {RUN}_master_flat_{FILTER}.fits
│       │   ├── {RUN}_bias.list
│       │   ├── {RUN}_dark.list
│       │   ├── {RUN}_flat_{FILTER}.list
│       │   ├── {RUN}_image_{TARGET}.list
│       │   └── {RUN}_proc_{TARGET}.list
│       │
│       ├── {TARGET}/               # Per-target results
│       │   ├── {RUN}/              # Processed science frames
│       │   │   └── proc*.fits
│       │   ├── centroiding/
│       │   │   ├── centroids.fits
│       │   │   ├── poststamps_{STAR}.fits
│       │   │   └── plots/
│       │   └── photometry/
│       │       ├── photometry_aper{N}.fits
│       │       ├── differential_summary.txt
│       │       ├── precision_metrics.fits
│       │       └── plots/
│       │
│       └── logs/                   # Pipeline logs
│           └── {INSTRUMENT}_{YYYYMMDD}_{RUN}.log
```

### Key Directories

- **`data/`**: Raw FITS files from the telescope (organized by instrument and date)
- **`bandersnatch_runs/configs/`**: All configuration files
- **`bandersnatch_runs/{RUN_NAME}/`**: Output for each processed night
- **`calib/`**: Master calibration frames and file lists
- **`{TARGET}/`**: Per-target science products

## Configuration

The pipeline uses YAML configuration files. You need several configuration files:

### Date Configuration Files

**Location**: `~/bandersnatch_runs/configs/{YYYYMMDD}.yaml`

This is the main configuration file for each observing night. Example:
```yaml
# Date configuration for observations on 2025-12-15
instrument_settings:
  inst: "SPIRIT"              # Instrument name (must match instrument config)
  date: "20251215"            # Observation date (YYYYMMDD format)
  run: "1"                    # Run number (usually "1")
  discard_n_first_science: 0  # Number of initial science frames to discard

processing_flags:
  to_make_lists: true                # Create file lists from raw data
  to_make_master_bias: true         # Create master bias frame
  to_make_master_dark: true         # Create master dark frame
  to_make_master_flat: true         # Create master flat fields
  to_make_bad_pixel_map: false      # Create bad pixel map from calibrations
  to_reduce_science_images: true    # Apply calibrations to science frames
  to_centroid: true                 # Perform centroiding
  to_aperture_photometry: true      # Perform aperture photometry
  to_run_analysis: true             # Run precision analysis and diagnostic plots

calibration_params:
  image_extension: 0           # FITS extension containing image data
  bias_MAD_clip: 5            # Sigma clipping for bias combination
  bias_MAD_nlimit: 0          # Pixel limit for bias clipping
  dark_MAD_clip: 5            # Sigma clipping for dark combination
  dark_MAD_nlimit: 5          # Pixel limit for dark clipping
  flat_MAD_clip: 3            # Sigma clipping for flat combination
  flat_MAD_nlimit: 5          # Pixel limit for flat clipping
  
  # Skip creating calibrations if they already exist (optional)
  skip_existing_bias: false   # Skip bias if master file exists
  skip_existing_dark: false   # Skip dark if master file exists
  skip_existing_flat: false   # Skip flat if master file exists
  skip_existing_lists: false  # Skip lists if they already exist
  
  # Force using date-based backup flats from master_flats.yaml
  force_backup_flats: false   # true = always use backup flats
  
  # Backup calibration frames (optional - for nights with insufficient calibrations)
  # backup_master_bias: "/path/to/backup_master_bias.fits"
  # backup_master_dark: "/path/to/backup_master_dark.fits"
  # backup_master_flats:
  #   zYJ: "/path/to/backup_master_flat_zYJ.fits"

centroid_settings:
  boxsize: 17                  # Half-width of centroiding box (pixels)
  nlimit_centroid: 5           # Pixel limit for sky background clipping
  clip_centroid: 5             # Sigma clipping for sky background
  sky_sigma: 5                 # Threshold for pixel selection (sigma above sky)
  flux_above_value: 500        # Flux threshold for diagnostics (ADU)
  mask_centroid_pixels: true   # Blank the stars in the saved cutouts
  
  # Star 0 positions for each target (DICTIONARY FORMAT - NOT LIST!)
  # Keys must match target names found in image lists
  star0_positions:
    TOI-696c: [465.20539, 661.97652]    # [x, y] position of target star
    Sp1255-5928: [512.3, 489.1]         # Another target if present

photometry_settings:
  PHPADU: 1.0                  # Photons per ADU (usually 1.0 if using gain)
  aper_min: 2                  # Smallest aperture radius (pixels)
  aper_max: 12                 # Largest aperture radius (pixels)
  median_filter_window: 21     # Frames in the running median used to find outliers
  time_bin_size: 0.005         # Bin width for the plots (days)
  SKYRAD_inner: 15             # Inner radius of sky annulus (pixels)
  SKYRAD_outer: 25             # Outer radius of sky annulus (pixels)
  sky_suppress: false          # Force sky to near-zero (for testing)
  exact_apertures: false       # true = exact pixel/circle overlap weights (IDL APER /EXACT);
                               # false = approximate pixel fractions (default, ~10x faster)

paths:
  topdir: "/path/to/topdir"    # Folder holding Observations/ and bandersnatch_runs/

# Optional: advanced streaming settings
save_processed_images_streaming: false  # Save intermediate processed images

logging:
  level: "INFO"                          # DEBUG, INFO, WARNING, ERROR
  console_output: true                   # Print to console
  file_output: true                      # Write to log file
  log_dir: "logs"                        # Log directory (relative to run output)
  log_filename: "{inst}_{date}_{run}.log"
  max_file_size_mb: 50                   # Log rotation size
  backup_count: 5                        # Number of log backups
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
```

### Instrument Configuration

**Location**: `~/bandersnatch_runs/configs/{INSTRUMENT}.yaml`

This file is where *all* instrument-specific behaviour is declared. Adding a new
camera should mean writing one of these and nothing else. Every key has a
default equal to the pipeline's historical behaviour, so a config written before
this system existed keeps working untouched.

#### Minimal example (SPECULOOS cameras)

```yaml
instrument_name: "SPIRIT"
telescope_diameter: 1.0       # metres
observatory_altitude: 2440    # metres
gain: 5.092                   # electrons per ADU
phpadu: 6.36                  # photons per ADU
plate_scale: 0.309            # arcsec per pixel (needed by precision_plots.py)
saturation_threshold: 11000
scintillation:
  C_Y: 1.56
  H: 8000
bad_pixel_correction:
  hot_sigma_threshold: 5
  cold_sigma_threshold: 5
  flat_threshold: 0.1
  overwrite_existing: false
```

`scintillation` is used only for the predicted noise. `C_Y` depends on the site:
Osborn et al. (2015, MNRAS 452, 1707) give 1.56 for Paranal, 1.30 for La Palma,
1.42 for Cerro Tololo and 1.63 for Mauna Kea, with a mean of 1.5. `H` is the scale
height of the atmosphere in metres.

Plate scales in use: 0.309 for the SPIRIT infrared camera (12 µm pixels at the
1 m telescopes' 8.0 m focal length, both read from the frame headers), 0.35 for
the Andor iKon-L cameras (13.5 µm pixels, the published SPECULOOS value), 0.389
for LCO SINISTRO (its `PIXSCALE` keyword) and 0.333 for INT/WFC (`SECPPIX`).

Everything below is inherited by default: a single-extension file, frames typed
by `IMAGETYP` containing LIGHT/DARK/BIAS/FLAT, `FILTER`, `OBJECT`, `BJD-OBS`
already barycentred, a `bias, dark, flat` reduction chain and raw data at
`{topdir}/Observations/{inst}/images/{date}`.

#### Full schema

| Key | Default | Meaning |
|---|---|---|
| `raw_dir` | `{topdir}/Observations/{inst}/images/{date}` | Template for the raw frame directory. Placeholders: `{topdir}`, `{inst}`, `{date}`, `{detector}`. Overridable per night in the date config's `paths` block. |
| `file_patterns` | `["*.fits", "*.fits.fz", "*.fts", "*.fit"]` | Glob patterns for raw frames. |
| `search_subdirectories` | `true` | Also search one level of subdirectory. |
| `header_hdus` | `[0]` | HDUs whose headers are merged, later entries winning. `data` means the selected detector's own HDU. |
| `detectors` | one detector, HDU 0 | Per-detector geometry and properties (below). |
| `default_detector` | first defined | Which detector to process. Override with `instrument_settings.detector` or `--detector`. |
| `coordinates` | `trimmed` | Whether star positions in `targets.yaml` are `raw` (untrimmed) or `trimmed` pixels. |
| `keywords` | SPECULOOS names | How to read each metadata item (below). |
| `time` | `BJD-OBS`, already barycentric | How to derive mid-exposure BJD_TDB (below). |
| `observatory` | none | `{lat, lon, height}` in degrees and metres. Enables the barycentric correction and the solar-midnight dusk/dawn split. |
| `classification` | `IMAGETYP` substrings | Ordered frame-typing rules (below). |
| `dome_flat` | none | A rule matching dome flats, so they form their own session. |
| `flat_sources` | all | Restrict which flat sessions are combined, e.g. `[sky]` or `[dome]`. |
| `reduction.steps` | `[bias, dark, flat]` | The ordered reduction recipe. `[]` for images that are already calibrated. |
| `reduction.overscan` | `{method: median}` | `median` (a per-frame scalar), `row_median`, or `polynomial` with `order`. |
| `fringe` | see below | Fringe-map and fringe-fit settings. |
| `plate_scale` | none | Arcsec per pixel. Required by `precision_plots.py`. |

**Detectors.** One entry per readout. `trim` and `overscan` are FITS sections,
1-based and inclusive, x first, exactly as they appear in headers.

```yaml
detectors:
  CCD4:
    hdu: extension4          # integer index or EXTNAME
    trim: "[54:2101,1:4096]"
    overscan: "[2102:2154,1:4096]"
    gain: 2.9                # electrons per ADU
    read_noise: 5.8          # electrons
    saturation: 65535
    bad_columns: [1743, 1744]  # trimmed x, seeds the bad pixel map
default_detector: CCD4
```

One detector is processed per run. To reduce a second chip, run again with
`--detector CCD2`.

**Keywords.** Four forms, so that fallbacks and simple derivations need no code:

```yaml
keywords:
  exptime: EXPTIME                                   # a single keyword
  filter: {keyword: WFFBAND, strip: true}            # values are always stripped
  airmass: {keywords: [AIRMASS, AMSTART]}            # first one present wins
  altitude: {expr: "90 - 0.5*(ZDSTART + ZDEND)"}     # arithmetic on header values
```

Expressions see header values plus a few maths functions, and nothing else.

**Time.** The pipeline records mid-exposure BJD_TDB.

```yaml
time:
  keyword: MJD-OBS      # which keyword holds the timestamp
  format: mjd           # mjd | jd | isot
  scale: utc            # utc | tdb
  reference: start      # start (adds half the exposure) | mid
  barycentric: false    # true if the keyword is already barycentred
```

The default is `{keyword: BJD-OBS, format: jd, scale: tdb, reference: mid,
barycentric: true}`, a pass-through. When `barycentric` is false the correction
is applied towards the target's `ra`/`dec` from `targets.yaml`. A missing time
keyword is an error: a frame index is not a time.

**Classification.** An ordered list; the first match wins, and a frame matching
nothing is ignored and logged. Values match exactly after stripping, or use
`{regex: ...}`, `{contains: ...}` or `{equals: ...}`. Multiple keys in one
`where` are ANDed.

```yaml
classification:
  - {type: bias,    where: {OBSTYPE: BIAS}}
  - {type: ignore,  where: {OBJECT: {regex: "(?i)^NLtest"}}}
  - {type: flat,    where: {OBJECT: {regex: "(?i)flat"}}}
  - {type: fringe,  where: {OBJECT: {regex: "(?i)fringe"}}}
  - {type: science, where: {OBSTYPE: TARGET}}
```

Order matters. In the example above the linearity-test frames are excluded
before the flat rule can claim them.

**Reduction recipe.** An ordered list of steps, validated at start-up:
`overscan` must come first, `dark` requires `bias`, `fringe` must follow `flat`.
Missing calibration products are reported before any frame is read.

```yaml
reduction:
  steps: [overscan, bias, flat, fringe]
  overscan: {method: median}
```

**Fringe correction.** Used when `fringe` is in the recipe.

```yaml
fringe:
  highpass_sigma: 120        # separates large-scale sky from the fringe pattern
  template_smooth_sigma: 2   # suppresses template noise; see the warning below
  star_mask: {smooth: 3, threshold_mad: 4, dilate: 12, border: 40}
  fit: {plane: true, clip_sigma: 3, iterations: 3, subsample: 7}
```

The scale factor is fitted over the whole image rather than from a pair of
hand-placed boxes: on INT/WFC data the whole-image fit repeats to 1 per cent
between even and odd rows, where a single box pair scatters by about 20 per
cent. **Do not set `template_smooth_sigma` to zero.** Fitting against a template
that carries its own pixel noise biases the recovered scale low, by 15 to 25 per
cent on real data.

#### Example: INT Wide Field Camera

See `configs/WFC.yaml` for a complete multi-detector example. It exercises every
part of the schema: four extensions with per-chip gains, overscan and trim
sections, `OBSTYPE`/`OBJECT` classification, `WFFBAND` for the filter, altitude
derived from zenith distance, `MJD-OBS` converted to BJD, raw star coordinates,
and an `overscan, bias, flat, fringe` recipe with no dark step.

### Targets Configuration

**Location**: `~/bandersnatch_runs/configs/targets.yaml`

Defines reference star positions and tracking stars for each target. Now supports **date-based configurations** for targets that shift over time:
```yaml
targets:
  TOI-696c:
    - start_date: "20250101"              # Config valid from this date
      all_star_positions:                  # Reference positions [x, y]
        - [465.205, 661.977]               # Star 0 (target)
        - [523.45, 702.31]                 # Star 1 (comparison)
        - [412.89, 598.23]                 # Star 2 (comparison)
        - [550.12, 720.45]                 # Star 3 (comparison)
      tracking_star: 1                     # Index of tracking star (0-based)
    
    - start_date: "20251201"              # New config from Dec 2025
      all_star_positions:                  # Updated positions
        - [466.123, 663.045]               # Positions may drift over time
        - [524.234, 703.456]
        - [413.567, 599.123]
        - [551.234, 721.567]
      tracking_star: 1
  
  Sp1255-5928:
    - start_date: "20220101"              # Single config (no drift)
      all_star_positions:
        - [512.3, 489.1]                   # Star 0 (target)
        - [478.2, 512.8]                   # Star 1 (comparison)
        - [545.6, 456.3]                   # Star 2 (comparison)
      tracking_star: 1
```

**How it works**:
1. Pipeline finds which target(s) are in your data (from image filenames)
2. Looks up the target in `targets.yaml`
3. Finds the most recent `start_date` that is ≤ your observation date
4. Uses those reference positions
5. Calculates offset between your `star0_positions` (from date config) and reference
6. Applies that offset to all stars

**Target coordinates.** Add `ra` and `dec` to each entry. They are used for the
barycentric time correction, and are required whenever the instrument's `time`
block is not already barycentric. The run stops if they are missing, because the
times could then be wrong by up to 8.3 minutes. Write them in quotes as hours and
degrees, or as plain numbers in degrees.

```yaml
targets:
  KELT16:
    - start_date: "20170101"
      ra: "20:57:04.4386"
      dec: "+31:39:39.631"
      tracking_star: 0
      all_star_positions:
        - [263.0, 1924.6]     # raw, untrimmed CCD4 pixels
        - [486.0, 3263.0]
```

**Which pixel coordinates?** Positions are read off raw frames, before trimming,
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

**Legacy format** (single config, no dates):
```yaml
targets:
  TOI-696c:
    all_star_positions:
      - [465.205, 661.977]
      - [523.45, 702.31]
    tracking_star: 1
```

### Master Flats Configuration

**Location**: `~/bandersnatch_runs/configs/master_flats.yaml`

Defines date ranges for backup flat fields (similar to targets.yaml date-based system):
```yaml
filters:
  zYJ:
    - start_date: "20250101"
      path: "/path/to/topdir/bandersnatch_runs/SPIRIT2_20250115/calib/1_master_flat_zYJ.fits"
    
    - start_date: "20250501"
      path: "/path/to/topdir/bandersnatch_runs/SPIRIT2_20250515/calib/1_master_flat_zYJ.fits"
  
  I+z:
    - start_date: "20250101"
      path: "/path/to/topdir/bandersnatch_runs/SPIRIT2_20250120/calib/1_master_flat_I+z.fits"
```

The pipeline will:
1. Try to create flats from the current night's data
2. If insufficient flats, use the most recent backup from `master_flats.yaml`
3. If `force_backup_flats: true` in date config, always use backup flats

### Fringe Maps Configuration

**Location**: `~/bandersnatch_runs/configs/fringe_maps.yaml` (optional)

Lets one fringe map serve a whole observing run, or a night with too few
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

## Usage

### Single Night Processing

**Basic usage** (process everything):
```bash
conda activate bandersnatch
cd /path/to/bandersnatch
python src/run.py {topdir}/bandersnatch_runs/configs/20251215.yaml
```

This will:
1. Create file lists from raw data
2. Make master bias, dark, and flat frames
3. Reduce science images
4. Perform centroiding
5. Compute aperture photometry with differential photometry
6. Generate diagnostic plots and precision metrics

**Check outputs**:
```bash
# View log
less ~/bandersnatch_runs/SPIRIT_20251215/logs/SPIRIT_20251215_1.log

# Check calibrations
ls ~/bandersnatch_runs/SPIRIT_20251215/calib/

# View light curve summary
cat ~/bandersnatch_runs/SPIRIT_20251215/TOI-696c/photometry/differential_summary.txt
```

### Batch Processing

**Process multiple nights** from a list:

1. **Create a config list file** (`~/bandersnatch_runs/configs/december_runs.txt`):
```
20251201.yaml
20251202.yaml
20251203.yaml
20251215.yaml
```

2. **Run batch processing**:
```bash
cd /path/to/bandersnatch/src
./batch_run.sh --list december_runs.txt
```

**Alternative methods**:
```bash
# Process specific configs directly
./batch_run.sh 20251201.yaml 20251202.yaml 20251203.yaml

# Auto-discover all configs
./batch_run.sh --auto-discover

# With parallel processing (2 configs at once)
./batch_run.sh --list december_runs.txt --parallel 2

# Dry run (validate without processing)
./batch_run.sh --list december_runs.txt --dry-run

# Verbose output
./batch_run.sh --list december_runs.txt --verbose

# Resume from last failed run
./batch_run.sh --list december_runs.txt --resume
```

**Batch options**:
```bash
# Skip existing calibrations
./batch_run.sh --skip-existing-bias --skip-existing-dark --skip-existing-flat december_runs.txt

# Override aperture ranges
./batch_run.sh --aper-min 3 --aper-max 15 december_runs.txt

# Override centroiding boxsize
./batch_run.sh --boxsize 20 december_runs.txt

# Custom timeout (default 2 hours per config)
./batch_run.sh --timeout 3600 december_runs.txt  # 1 hour

# Override topdir
./batch_run.sh --topdir /mnt/external_drive december_runs.txt
```

**Batch output**:
```
~/bandersnatch_runs/batch_runs/batch_YYYYMMDD_HHMMSS/
├── summary_report.txt           # Success/failure summary
├── batch_run.log               # Complete batch log
├── 20251201.log                # Individual run logs
├── 20251201.status             # SUCCESS, FAILED, or TIMEOUT
├── 20251202.log
├── 20251202.status
└── ...
```

### Partial Pipeline Runs

**Run only specific stages**:
```bash
# Only create master calibrations (no science processing)
python src/run.py 20251215.yaml \
  --no-reduce-science \
  --no-centroid \
  --no-photometry

# Only centroiding and photometry (calibrations already exist)
python src/run.py 20251215.yaml \
  --no-make-lists \
  --no-make-bias \
  --no-make-dark \
  --no-make-flat \
  --no-reduce-science

# Only photometry (for reprocessing with different apertures)
python src/run.py 20251215.yaml \
  --no-make-lists \
  --no-make-bias \
  --no-make-dark \
  --no-make-flat \
  --no-reduce-science \
  --no-centroid \
  --aper-min 3 \
  --aper-max 20
```

**Note**: When disabling reduction, centroiding, OR photometry (partial workflow), the pipeline uses **traditional processing**. The memory-efficient **streaming processor** only runs when all three are enabled together.

### Reprocessing Stages

**Skip existing calibrations** (useful when rerunning after failures):
```bash
python src/run.py 20251215.yaml \
  --skip-existing-bias \
  --skip-existing-dark \
  --skip-existing-flat
```

**Force recreation** (opposite of skip):
```bash
python src/run.py 20251215.yaml \
  --no-skip-existing-bias \
  --no-skip-existing-dark \
  --no-skip-existing-flat
```

**Reprocess photometry with different parameters**:
```bash
# First run with default apertures (2-12 pixels)
python src/run.py 20251215.yaml

# Reprocess with larger apertures
python src/run.py 20251215.yaml \
  --no-make-lists \
  --no-make-bias \
  --no-make-dark \
  --no-make-flat \
  --no-reduce-science \
  --no-centroid \
  --aper-min 5 \
  --aper-max 25
```

**Reprocess centroiding with different boxsize**:
```bash
python src/run.py 20251215.yaml \
  --no-make-lists \
  --no-make-bias \
  --no-make-dark \
  --no-make-flat \
  --no-reduce-science \
  --boxsize 25
```

### Command-Line Overrides

**Override configuration settings**:
```bash
# Override date/instrument/run
python src/run.py 20251215.yaml --date 20251216 --inst SPIRIT2 --run 2

# Override logging
python src/run.py 20251215.yaml --verbose           # DEBUG level
python src/run.py 20251215.yaml --quiet             # WARNING level
python src/run.py 20251215.yaml --console-only      # No log file
python src/run.py 20251215.yaml --log-file custom.log

# Override centroiding
python src/run.py 20251215.yaml --boxsize 25

# Override photometry
python src/run.py 20251215.yaml --aper-min 3 --aper-max 20
```

## Pipeline Stages

### 1. File List Creation (`to_make_lists`)

**What it does**: Scans raw data directory and creates `.list` files categorizing images by type.

**Inputs**: 
- Raw FITS files in `~/data/{INSTRUMENT}/{DATE}/`

**Outputs**: 
```
~/bandersnatch_runs/{RUN_NAME}/calib/
├── {RUN}_bias.list           # Bias frame paths
├── {RUN}_dark.list           # Dark frame paths
├── {RUN}_flat_{FILTER}.list  # Flat field paths (per filter)
└── {RUN}_image_{TARGET}.list # Science frame paths (per target)
```

**Features**:
- Auto-detects image types from FITS headers (`IMAGETYP`)
- Searches previous nights for calibrations if insufficient frames found
- Supports both `.fits` and `.fits.fz` (compressed) files
- Can discard first N science frames (`discard_n_first_science`)
- Creates separate dawn/dusk flat lists for improved star rejection

**Skip option**: `--skip-existing-lists` or `skip_existing_lists: true`

### 2. Master Bias Creation (`to_make_master_bias`)

**What it does**: Combines bias frames using sigma-clipped median.

**Inputs**: 
- `{RUN}_bias.list`

**Outputs**: 
```
~/bandersnatch_runs/{RUN_NAME}/calib/
├── {RUN}_master_bias.fits    # Master bias frame
└── readoutnoise.txt          # Calculated readout noise (electrons)
```

**Algorithm**:
1. Load all bias frames
2. Apply sigma clipping (default: 5σ)
3. Compute median across frames
4. Calculate readout noise from first two bias frames

**Configuration**:
```yaml
calibration_params:
  bias_MAD_clip: 5      # Sigma threshold
  bias_MAD_nlimit: 0    # Pixel limit for clipping
```

**Skip option**: `--skip-existing-bias` or `skip_existing_bias: true`

**Backup**: If insufficient bias frames, uses `backup_master_bias` path from config.

### 3. Master Dark Creation (`to_make_master_dark`)

**What it does**: Combines bias-corrected dark frames, normalized by exposure time.

**Inputs**: 
- `{RUN}_dark.list`
- `{RUN}_master_bias.fits`

**Outputs**: 
```
~/bandersnatch_runs/{RUN_NAME}/calib/
├── {RUN}_master_dark.fits    # Master dark frame (e/sec/pixel)
└── darkcurrent.txt           # Calculated dark current (e/sec/pixel)
```

**Algorithm**:
1. Load all dark frames
2. Subtract master bias
3. Normalize by exposure time
4. Apply sigma clipping
5. Compute median across frames

**Configuration**:
```yaml
calibration_params:
  dark_MAD_clip: 5      # Sigma threshold
  dark_MAD_nlimit: 5    # Pixel limit for clipping
```

**Skip option**: `--skip-existing-dark` or `skip_existing_dark: true`

**Backup**: If no dark frames, uses `backup_master_dark` path from config.

### 4. Master Flat Creation (`to_make_master_flat`)

**What it does**: Combines bias/dark-corrected flat fields with advanced star rejection.

**Inputs**: 
- `{RUN}_flat_{FILTER}_dawn.list` and/or `{RUN}_flat_{FILTER}_dusk.list`
- Or legacy: `{RUN}_flat_{FILTER}.list`
- `{RUN}_master_bias.fits`
- `{RUN}_master_dark.fits`

**Outputs**: 
```
~/bandersnatch_runs/{RUN_NAME}/calib/
└── {RUN}_master_flat_{FILTER}.fits    # Master flat (one per filter)
```

**Algorithm** (dawn/dusk processing):
1. Process dawn flats separately:
   - Load, apply bias/dark corrections
   - Sigma clip and median combine
   - Normalize to median = 1
2. Process dusk flats separately (same steps)
3. If both sessions have ≥2 flats, median combine the two session masters
4. If only one session is good, use that session
5. Fallback to old-style processing if no dawn/dusk separation

**Why dawn/dusk separation?**: Stars appear in different positions in morning vs evening sky flats, improving rejection when combined.

**Configuration**:
```yaml
calibration_params:
  flat_MAD_clip: 3      # Sigma threshold (more aggressive)
  flat_MAD_nlimit: 5    # Pixel limit for clipping
  force_backup_flats: false  # Always use backup from master_flats.yaml
```

**Skip option**: `--skip-existing-flat` or `skip_existing_flat: true`

**Backup system**:
1. Try to create from current night's data
2. If insufficient flats → use `master_flats.yaml` (date-based lookup)
3. If not in `master_flats.yaml` → use `backup_master_flats` (legacy)
4. If `force_backup_flats: true` → skip step 1, go straight to backup

### 4b. Fringe Map Creation (`to_make_fringe_map`)

Runs only when `fringe` is in the instrument's reduction recipe.

**What it does**:
1. Reduces each dithered blank-sky frame through every step before `fringe`
2. Subtracts each frame's own median, then median-combines the stack
3. Removes the large-scale component with a wide high-pass filter
4. Writes `{run}_fringe_map_{filter}.fits`, with the unfiltered version in a
   second extension and provenance keywords in the header

Dithering is what removes the stars: at any pixel a star appears in at most one
or two frames, so the median rejects it without any star finding. On the INT/WFC
night of 2017-08-05, 0.004 per cent of star-free pixels survived above 5 MAD.

**Output**: `calib/{run}_fringe_map_{filter}.fits`

**Requirements**: at least three dithered frames, or an entry in
`fringe_maps.yaml`.

### 5. Science Frame Reduction (`to_reduce_science_images`)

The reduction chain is the instrument's `reduction.steps`, applied in order.
For the SPECULOOS cameras that is `bias, dark, flat`; for INT/WFC it is
`overscan, bias, flat, fringe`. Two steps are worth describing:

**Overscan** measures the bias level from the overscan strip on every frame and
subtracts it. This matters when the bias level drifts: on INT/WFC it moves by 10
to 50 ADU through a night against a z-band sky of about 200 ADU. The section
comes from the instrument config, never from the `BIASSEC` keyword, which on
WFC's CCD2 points at illuminated pixels. Trimming to the illuminated area
happens immediately afterwards, so everything downstream is in trimmed
coordinates.

**Fringe subtraction** scales the fringe map to each frame and subtracts it. The
scale is fitted over the whole image, using every star-free pixel, against a
smoothed and high-passed template, with a plane term to absorb the sky gradient.
Only `scale x template` is subtracted; the sky and its gradient are left for the
photometry's own annulus. The fitted scale is recorded per frame in
`frames.fits` and tracks the OH airglow through the night, which makes it a
natural decorrelation vector.


**What it does**: Applies calibrations to science images.

**Inputs**: 
- `{RUN}_image_{TARGET}.list`
- `{RUN}_master_bias.fits`
- `{RUN}_master_dark.fits`
- `{RUN}_master_flat_{FILTER}.fits`

**Outputs**: 
```
~/bandersnatch_runs/{RUN_NAME}/{TARGET}/{RUN}/
├── proc*.fits                        # Calibrated science frames
└── ../calib/{RUN}_proc_{TARGET}.list # List of processed frames
```

**Algorithm**:
```
reduced = (raw - bias - dark×exp_time) / flat
```

**Note**: With **streaming processing** enabled (all three flags: reduce + centroid + photometry), processed images are NOT saved to disk by default. Set `save_processed_images_streaming: true` to save them. Precision analysis and diagnostic plots require `to_run_analysis: true` as a separate step.

### 6. Centroiding (`to_centroid`)

**What it does**: Measures precise stellar positions using connected-component analysis.

**Inputs**: 
- Processed science frames (or raw frames in streaming mode)
- `star0_positions` from date config
- `targets.yaml` for all star positions and tracking star

**Outputs**: 
```
~/bandersnatch_runs/{RUN_NAME}/{TARGET}/centroiding/
├── centroids.fits              # Table of positions vs time
├── poststamps_{STAR}.fits      # Image cutouts for each star
└── plots/                      # Diagnostic plots
    ├── xc_star_0.png
    ├── yc_star_0.png
    ├── x_width_star_0.png
    └── ...
```

**Algorithm**:
1. For each frame:
   - Extract postage stamp around each star
   - Measure sky background in annulus
   - Identify pixels >N sigma above sky
   - Use 4-connected component analysis on tracking star
   - Choose largest/central component
   - Calculate centroid of component
   - Apply same offset to all stars
2. Store positions, PSF widths, brightness, etc.

**Configuration**:
```yaml
centroid_settings:
  boxsize: 17                   # Postage stamp half-width
  sky_sigma: 5                  # Threshold for pixel selection
  mask_centroid_pixels: true    # Blank the stars in the saved cutouts
```

**Output table columns**:
- `BJD`: Barycentric Julian Date
- `File`: Path to science frame
- `airmass`: Airmass during observation
- `xc`, `yc`: Centroid positions (all stars)
- `x_bright`, `y_bright`, `val_bright`: Brightest pixel
- `x_width`, `y_width`: PSF FWHM estimates
- `n_pixels_above`: Pixels above flux threshold
- `sig3_pixels`, `sig5_pixels`, `sig10_pixels`: Pixels >N sigma

**Diagnostic plots**: Time series of all centroid metrics for each star.

### 7. Aperture Photometry (`to_aperture_photometry`)

**What it does**: Extracts flux in multiple apertures with differential photometry and outlier rejection.

**Inputs**: 
- Processed science frames
- `centroids.fits`
- Instrument config (gain, scintillation parameters)
- Calibration diagnostics (readout noise, dark current)

**Outputs**: 
```
~/bandersnatch_runs/{RUN_NAME}/{TARGET}/photometry/
├── photometry_aper{N}.fits        # One file per aperture radius
├── differential_summary.txt       # Best aperture, precision metrics
├── precision_metrics.fits         # Detailed table for all apertures
└── plots/                         # Light curves and diagnostics
    ├── diff_flux_aper{N}.png
    ├── flux_aper{N}_all_stars.png
    ├── flux_norm_aper{N}_star_{N}.png
    └── sky_all_stars.png
```

**Algorithm**:
1. For each aperture radius (aper_min to aper_max):
   - Extract flux in circular aperture at centroid position
   - Measure sky in annulus (SKYRAD_inner to SKYRAD_outer)
   - Subtract sky × area from flux
   - Convert ADU to electrons using gain
   
2. **Outlier detection** (rolling window, 4σ):
   - Detect outliers in each star's light curve
   - Remove frames where target is outlier
   - Remove frames where ALL comparison stars are outliers
   - Interpolate comparison star outliers (median filter)

3. **Comparison star optimization**:
   - Test all combinations of comparison stars
   - Choose combination that minimizes scatter
   - Create differential light curve: target / Σ(good_comparisons)

4. **Secondary differential cleaning**:
   - Apply rolling window outlier detection to differential flux
   - Remove remaining outliers

5. **Precision analysis**:
   - Calculate theoretical precision (photon noise, scintillation, sky, readout, dark)
   - Calculate observed precision (rolling 10-min window)
   - Identify best aperture

**Configuration**:
```yaml
photometry_settings:
  aper_min: 2               # Smallest aperture
  aper_max: 12              # Largest aperture
  SKYRAD_inner: 15          # Sky annulus inner radius
  SKYRAD_outer: 25          # Sky annulus outer radius
  exact_apertures: false    # Exact geometric pixel weights at the aperture edge (IDL /EXACT)
```

**Output table columns** (per aperture):
- `BJD`: Time
- `File`: Frame path
- `outlier_flag`: Bitmask of which stars were outliers
- `flux`, `flux_err`: Raw flux and error (all stars)
- `flux_norm`, `flux_norm_err`: Normalized flux
- `sky`, `sky_err`: Sky background
- `diff_flux`, `diff_flux_err`: Differential flux (target only)
- `good_star_mask`: Which comparison stars were used

**Differential summary** format:
```
# Main Summary
# Aperture_radius  Diff_flux_std_dev  N_frames_used  sigma_scint_value
              5        0.002345             145         7.520e-04
              6        0.002123             145         7.520e-04  <- Best
              7        0.002456             145         7.520e-04
              ...

# Star_0_data (target)
# Aperture_radius  sigma_prec  sky_background  sigma_obs_10min
              5    0.001234           125.3        0.002345
              6    0.001123           125.3        0.002123
              ...

# Star_1_data (comparison)
# ...
```

`sigma_scint_value` is the predicted scintillation noise of one exposure, as a
fraction of the star's flux.

### 8. Post-Processing Analysis (`to_run_analysis`)

**What it does**: Runs precision analysis and generates diagnostic plots independently of the photometry extraction step.

**When to use**: This flag is independent of the photometry extraction. It can be re-run without re-extracting photometry — useful for regenerating plots or recalculating precision metrics after adjusting parameters.

**Inputs**:
- Existing `photometry_aper{N}.fits` files from a previous photometry run
- Instrument config (gain, scintillation parameters)
- Calibration diagnostics (readout noise, dark current)

**Outputs**:
~/bandersnatch_runs/{RUN_NAME}/{TARGET}/photometry/
├── differential_summary.txt       # Best aperture, precision metrics
├── precision_metrics.fits         # Detailed table for all apertures/stars
└── plots/                         # Light curves and diagnostics
├── diff_flux_aper{N}.png
├── flux_aper{N}_all_stars.png
├── flux_norm_aper{N}star{N}.png
└── sky_all_stars.png

**Algorithm**:
1. Load all existing `photometry_aper{N}.fits` tables
2. Calculate theoretical precision (photon noise, scintillation, sky, readout, dark)
3. Calculate observed precision (rolling 10-minute window)
4. Create summary files (`differential_summary.txt`, `precision_metrics.fits`)
5. Generate diagnostic plots

**Note**: Neither the streaming nor the traditional photometry extraction path runs analysis or generates plots automatically. You **must** set `to_run_analysis: true` to get precision metrics and diagnostic plots.

**Reprocessing example** (just regenerate analysis and plots):
```bash
python src/run.py 20251215.yaml \
  --no-make-lists \
  --no-make-bias \
  --no-make-dark \
  --no-make-flat \
  --no-reduce-science \
  --no-centroid \
  --no-photometry \
  --run-analysis
```

## Output Structure

### Calibration Outputs
```
~/bandersnatch_runs/{RUN_NAME}/calib/
├── 1_master_bias.fits           # Master bias frame
├── 1_master_dark.fits           # Master dark (e/sec/pixel)
├── 1_master_flat_zYJ.fits       # Master flat for zYJ filter
├── readoutnoise.txt             # Readout noise (electrons)
├── darkcurrent.txt              # Dark current (e/sec/pixel)
├── 1_bias.list                  # List of bias frames used
├── 1_dark.list                  # List of dark frames used
├── 1_flat_zYJ_dawn.list         # Dawn flat frames
├── 1_flat_zYJ_dusk.list         # Dusk flat frames
├── 1_image_TOI-696c.list        # Science frames for target
└── 1_proc_TOI-696c.list         # Processed science frames
```

### Science Outputs (per target)
```
~/bandersnatch_runs/{RUN_NAME}/TOI-696c/
├── 1/                           # Processed frames (if saved)
│   ├── procfile001.fits
│   ├── procfile002.fits
│   └── ...
│
├── centroiding/
│   ├── centroids.fits           # Main centroiding table
│   ├── poststamps_0.fits        # Target star cutouts (3D cube)
│   ├── poststamps_1.fits        # Comparison 1 cutouts
│   ├── poststamps_2.fits        # Comparison 2 cutouts
│   └── plots/
│       ├── xc_star_0.png        # X position vs time
│       ├── yc_star_0.png        # Y position vs time
│       ├── x_width_star_0.png   # PSF width vs time
│       └── ... (all metrics for all stars)
│
└── photometry/
    ├── photometry_aper2.fits    # Aperture 2 results
    ├── photometry_aper3.fits    # Aperture 3 results
    ├── ...
    ├── photometry_aper12.fits   # Aperture 12 results
    ├── differential_summary.txt # Best aperture summary
    ├── precision_metrics.fits   # Complete precision analysis
    └── plots/
        ├── diff_flux_aper6.png         # Differential light curve
        ├── flux_aper6_all_stars.png    # Raw flux (all stars)
        ├── flux_norm_aper6_star_0.png  # Normalized flux (target)
        ├── flux_norm_aper6_star_1.png  # Normalized flux (comp 1)
        └── sky_all_stars.png           # Sky background vs time
```

### Log Files
```
~/bandersnatch_runs/{RUN_NAME}/logs/
├── SPIRIT_20251215_1.log        # Main pipeline log
├── 20251215.yaml                # Copy of date config used
└── targets_used.yaml            # Copy of relevant target configs
```

## Post-Processing Tools

### Convert to Juliet Format

Create light curve files compatible with the `juliet` transit fitting package:
```bash
python src/create_juliet_lc.py \
  ~/                                    # topdir
  SPIRIT_20251215                       # run_name
  TOI-696c                              # target_name
  6                                     # aperture_number
  SPIRIT2                               # instrument_name
  -o lc.dat                             # output file (optional)
```

**Output** (`lc.dat`):
```
# BJD          flux         flux_err     instrument  theta1(sky)  theta2(xc)  theta3(yc)  theta4(x_width)  theta5(y_width)  theta6(airmass)
2459123.45678  1.00234e+05  234.5        SPIRIT2     0.234        -0.123      0.456       -0.234           0.123            0.345
2459123.45789  1.00189e+05  235.1        SPIRIT2     0.245        -0.134      0.467       -0.245           0.134            0.356
...
```

All theta columns are normalized to [-1, 1] range for use in GP regression.

### Generate Precision Plots

Create precision vs brightness plots for all targets:
```bash
python src/precision_plots.py \
  --topdir ~/                           # Base directory
  --config-dir ~/bandersnatch_runs/configs  # Config location
  --filter-name zYJ                     # Filter name
  --instrument-name SPIRIT2             # Instrument name
  --verbose                             # Show debug output
```

This will:
1. Auto-discover all processed runs
2. Find targets with completed photometry
3. Load stellar parameters from `ml_40pc.txt`
4. Generate precision vs flux plots using `mphot`
5. Save plots to `photometry/plots/precision_vs_brightness_{TARGET}_{RUN}.png`

**Options**:
```bash
--dry-run           # Show what would be processed without generating plots
--verbose           # Enable debug logging
```

## Advanced Features

### Streaming Processing

**What it is**: Memory-efficient single-pass processing of reduction → centroiding → photometry.

**When it's used**: Automatically enabled when all three flags are true:
```yaml
processing_flags:
  to_reduce_science_images: true
  to_centroid: true
  to_aperture_photometry: true
```

**Benefits**:
- Reduces disk I/O (doesn't write/read intermediate processed images)
- Lower memory footprint
- Faster processing
- Produces identical photometry tables to traditional processing

**Note**: Streaming processing extracts photometry but does not run precision analysis or generate diagnostic plots. Set `to_run_analysis: true` to run these as a separate step after extraction.

**Optionally save processed images**:
```yaml
save_processed_images_streaming: true  # Saves to {TARGET}/{RUN}/ directory
```

**When traditional processing is used**:
- Any of the three flags is false
- Running only certain stages (e.g., just photometry)

### Staged Pipeline (Batch Processing)

**What it is**: Three-stage pipelined processing for batch runs with slow storage.

**Use case**: Raw data on slow NAS, fast local SSD available for processing.

**How it works**:
```
Stage 1 (Data N):   Copy raw data to local disk
Stage 2 (Data N):   Process on local disk (fast I/O)
Stage 3 (Data N):   Copy results back to NAS

Timeline:
  [Copy N] → [Process N] → [Copy N back]
             [Copy N+1] → [Process N+1] → [Copy N+1 back]
                          [Copy N+2] → [Process N+2] → ...
```

**Usage**:
```bash
cd src/
./batch_run.sh \
  --staged \
  --staging-dir /mnt/fast_local_ssd \
  --list december_runs.txt
```

**Options**:
```bash
--staged                        # Enable staged processing
--staging-dir /path/to/fast/disk  # Local staging location
--max-retries 10               # Copy retry attempts (default: 10)
--retry-interval 60            # Seconds between retries (default: 60)
```

**How paths are handled**:
- Raw data copied from: `{topdir}/data/{inst}/{date}/` → `{staging-dir}/data/{inst}/{date}/`
- Processing happens in: `{staging-dir}/bandersnatch_runs/{run_name}/`
- Results copied back to: `{topdir}/bandersnatch_runs/{run_name}/`

### Force Using Backup Flats

If you have high-quality master flats and want to always use them:

1. Set up `master_flats.yaml` with date ranges
2. In your date config:
```yaml
calibration_params:
  force_backup_flats: true
```

This skips flat creation entirely and uses the date-based backup system.

### Masking Centroid Pixels

```yaml
centroid_settings:
  mask_centroid_pixels: true
```

This blanks the bright pixels of each star in the saved cutouts
(`poststamps_{STAR}.fits`). It does not change the photometry.

## Troubleshooting

### Pipeline fails with "No flat field lists found"

**Problem**: No flat images were taken this night, or they're insufficient.

**Solutions**:
1. Check that flat images exist: `ls ~/data/{INSTRUMENT}/{DATE}/`
2. Verify flat images have correct `IMAGETYP` header
3. Use backup flats:
```yaml
   calibration_params:
     backup_master_flats:
       zYJ: "/path/to/good_master_flat_zYJ.fits"
```
4. Or set up `master_flats.yaml` for automatic date-based fallback

### Pipeline fails with "Target not found in targets.yaml"

**Problem**: Target name from science images doesn't match `targets.yaml`.

**Debug**:
```bash
# Check what targets were found
ls ~/bandersnatch_runs/{RUN_NAME}/calib/*_image_*.list

# Check targets.yaml
grep "^  " ~/bandersnatch_runs/configs/targets.yaml
```

**Solution**: Add target to `targets.yaml` or fix target name in FITS `OBJECT` header.

### Pipeline fails with "star0_positions must be dictionary"

**Problem**: Using old list format for `star0_positions`.

**Fix**: Change from:
```yaml
star0_positions:
  - [465.205, 661.977]
```

To:
```yaml
star0_positions:
  TOI-696c: [465.205, 661.977]
```

### "Mismatch: found N targets but M star0_positions"

**Problem**: Number of targets in data doesn't match `star0_positions` entries.

**Debug**:
```bash
# See what targets pipeline found
grep "Found targets" ~/bandersnatch_runs/{RUN_NAME}/logs/*.log

# Check your star0_positions
grep -A 5 "star0_positions:" ~/bandersnatch_runs/configs/{DATE}.yaml
```

**Solution**: Add/remove entries in `star0_positions` to match discovered targets.

### Centroiding produces NaN values

**Problem**: Stars are too faint or tracking star selection is wrong.

**Solutions**:
1. Check `boxsize` is appropriate (try increasing to 20-25)
2. Check `sky_sigma` threshold (try decreasing to 3-4)
3. Verify tracking star is brightest/most isolated star
4. Check raw images for clouds, cosmic rays, etc.

### Photometry scatter is high

**Problem**: Poor comparison star selection or bad frames.

**Debug**:
```bash
# Check differential_summary.txt
cat ~/bandersnatch_runs/{RUN_NAME}/{TARGET}/photometry/differential_summary.txt

# Look at diagnostic plots
open ~/bandersnatch_runs/{RUN_NAME}/{TARGET}/photometry/plots/diff_flux_aper*.png
```

**Solutions**:
1. Try different aperture radii (check differential_summary.txt for best)
2. Increase sky annulus: `SKYRAD_inner: 20, SKYRAD_outer: 30`
3. Check that comparison stars are similar brightness to target
4. Verify no clouds/moon/twilight in observations

### "No images were successfully processed"

**Problem**: All images failed during processing.

**Debug**: Check the log file:
```bash
grep -i "error\|failed" ~/bandersnatch_runs/{RUN_NAME}/logs/*.log
```

**Common causes**:
- Wrong `image_extension` (try 0 or 1)
- Corrupted FITS files
- Missing calibration frames
- Disk space full

### Batch run gets stuck

**Problem**: One config hangs indefinitely.

**Solution**: Use timeout:
```bash
./batch_run.sh --timeout 3600 --list configs.txt  # 1 hour per config
```

### Permission denied errors

**Problem**: Pipeline can't write to output directory.

**Solutions**:
```bash
# Fix permissions
chmod -R u+w ~/bandersnatch_runs/

# Check disk space
df -h ~/

# Verify topdir path is correct
grep topdir ~/bandersnatch_runs/configs/{DATE}.yaml
```

### ImportError: No module named 'mphot'

**Problem**: Environment not properly set up.

**Solution**:
```bash
conda activate bandersnatch
pip install mphot
```

### Streaming processing is not saving processed images

**Expected behavior**: By default, streaming processing doesn't save intermediate files.

**To save them**:
```yaml
save_processed_images_streaming: true
```

Or use traditional processing (disable one of the three main flags).

---

## Questions or Issues?

If you encounter problems not covered here:

1. Check the log file in `~/bandersnatch_runs/{RUN_NAME}/logs/`
2. Run with `--verbose` for detailed debug output
3. Try a `--dry-run` with batch processing to validate configs
4. Check that all config files are present and properly formatted

## Contributing

When reporting issues, please include:
- Full command used
- Relevant sections of log file
- Configuration file (with paths anonymized if needed)
- Python/package versions: `conda list`

## Licence and credits

bandersnatch is free to use and adapt under the [BSD 3-clause licence](LICENSE).
Its photometry follows the IDL Astronomy User's Library, and its file sorting began
in the NGTS and SPECULOOS pipelines; [CREDITS.md](CREDITS.md) has the details.
