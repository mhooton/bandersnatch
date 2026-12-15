# Describing a camera

Everything quoits knows about a camera is in one file,
`quoits_runs/configs/{INSTRUMENT}.yaml`. Adding a camera means writing one of
these and nothing else.

Four are [included](https://github.com/mhooton/quoits/tree/main/src/quoits/cameras) and
used if you don't have your own file of the same name. `quoits cameras` lists them.
`WFC.yaml`, for the Isaac Newton Telescope, uses almost every feature on this page and
is commented throughout: `quoits cameras WFC` prints it.

## A simple camera

The defaults suit a camera that writes one image per file, with `IMAGETYP`, `FILTER`
and `OBJECT` in the header, and whose images need bias, dark and flat corrections.
For one of those this is enough:

```yaml
instrument_name: "MYCAMERA"
telescope_diameter: 1.0        # metres
plate_scale: 0.35              # arcsec per pixel
gain: 1.0                      # electrons per ADU
phpadu: 1.0                    # photons per ADU
scintillation: {C_Y: 1.56, H: 8000}
observatory: {lat: 28.76, lon: -17.88, height: 2350}
time: {keyword: MJD-OBS, format: mjd, scale: utc, reference: start}
```

Check the `time` line against your own headers. If you leave it out, quoits
expects a `BJD-OBS` keyword that is already barycentric, as SPECULOOS headers have.

## Noise and bad pixels

`scintillation` is used only for the predicted noise. `C_Y` depends on the site:
[Osborn et al. (2015)](https://arxiv.org/abs/1506.06921) give 1.56 for Paranal, 1.30
for La Palma, 1.42 for Cerro Tololo and 1.63 for Mauna Kea, with a mean of 1.5. `H`
is the scale height of the atmosphere in metres.

To make a map of bad pixels and fill them in, add this and set
`to_make_bad_pixel_map: true` in the night's file:

```yaml
bad_pixel_correction:
  hot_sigma_threshold: 5       # in the master dark
  cold_sigma_threshold: 5
  flat_threshold: 0.1          # in the master flat
  overwrite_existing: false
```

## All the settings

| Key | Default | Meaning |
|---|---|---|
| `raw_dir` | `{topdir}/Observations/{inst}/images/{date}` | Template for the raw frame directory. Placeholders: `{topdir}`, `{inst}`, `{date}`, `{detector}`. Overridable per night in the date config's `paths` block. |
| `file_patterns` | `["*.fits", "*.fits.fz", "*.fts", "*.fit"]` | Glob patterns for raw frames. |
| `search_subdirectories` | `true` | Also search one level of subdirectory. |
| `header_hdus` | `[0]` | HDUs whose headers are merged, later entries winning. `data` means the selected detector's own HDU. |
| `detectors` | one detector, HDU 0 | Per-detector geometry and properties. |
| `default_detector` | first defined | Which detector to process. Override with `instrument_settings.detector` or `--detector`. |
| `coordinates` | `trimmed` | Whether star positions in `targets.yaml` are `raw` (untrimmed) or `trimmed` pixels. |
| `keywords` | SPECULOOS names | How to read each metadata item. |
| `time` | `BJD-OBS`, already barycentric | How to derive mid-exposure BJD_TDB. |
| `observatory` | none | `{lat, lon, height}` in degrees and metres. Enables the barycentric correction and the solar-midnight dusk/dawn split. |
| `classification` | `IMAGETYP` substrings | Ordered frame-typing rules. |
| `dome_flat` | none | A rule matching dome flats, so they form their own session. |
| `flat_sources` | all | Restrict which flat sessions are combined, e.g. `[sky]` or `[dome]`. |
| `reduction.steps` | `[bias, dark, flat]` | The ordered reduction recipe. `[]` for images that are already calibrated. |
| `reduction.overscan` | `{method: median}` | `median` (a per-frame scalar), `row_median`, or `polynomial` with `order`. |
| `fringe` | see below | Fringe-map and fringe-fit settings. |
| `plate_scale` | none | Arcsec per pixel. Required by `precision_plots.py`. |

## Detectors

One entry per readout. `trim` and `overscan` are FITS sections,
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

## Keywords

Four forms, so that fallbacks and simple derivations need no code:

```yaml
keywords:
  exptime: EXPTIME                                   # a single keyword
  filter: {keyword: WFFBAND, strip: true}            # values are always stripped
  airmass: {keywords: [AIRMASS, AMSTART]}            # first one present wins
  altitude: {expr: "90 - 0.5*(ZDSTART + ZDEND)"}     # arithmetic on header values
```

Expressions see header values plus a few maths functions, and nothing else.

## Time

The pipeline records mid-exposure BJD_TDB.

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

## Frame types

An ordered list; the first match wins, and a frame matching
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

## Reduction recipe

An ordered list of steps, validated at start-up:
`overscan` must come first, `dark` requires `bias`, `fringe` must follow `flat`.
Missing calibration products are reported before any frame is read.

```yaml
reduction:
  steps: [overscan, bias, flat, fringe]
  overscan: {method: median}
```

## Fringe correction

Used when `fringe` is in the recipe.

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
