# Plotting and exporting

These commands work on a finished run. In the first two, the first argument is your
`topdir`.

## Plot a light curve

```bash
quoits plot /path/to/topdir MYCAMERA_20260314 MyStar 8 \
  --time-bin-size 0.005 --output transit.png
```

`8` is the aperture radius. `--time-bin-size` is in days. There are options for the axis
limits, colours and labels; `--help` lists them.

## Export for juliet

[juliet](https://juliet.readthedocs.io) fits transits. To write a light curve in its
format:

```bash
quoits juliet /path/to/topdir MYCAMERA_20260314 MyStar 8 MYCAMERA -o lc.dat
```

The last name is what juliet will call the instrument. The columns are:

1. BJD
2. relative flux
3. its error
4. the instrument's name
5. sky
6. x position
7. y position
8. x width
9. y width
10. airmass

Columns 5 to 10 are for modelling trends that follow the observing conditions, and are
scaled to run from −1 to 1.

## Compare precision with brightness

`quoits precision` compares the precision of all your targets with what
[mphot](https://pypi.org/project/mphot/) predicts. Install what it needs with
`pip install "quoits[precision]"`. It was written for SPECULOOS targets
and needs three files that aren't included: a table of stars, `ml_40pc.txt`, and curves
of the filter's transmission and the detector's efficiency.
