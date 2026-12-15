---
myst:
  html_meta:
    description: Time-series photometry of defocused stars. bandersnatch turns a night of telescope images into light curves, for any camera you can describe in a YAML file.
---

# bandersnatch

**From a night of telescope images to light curves**, for any camera you can
describe in a short YAML file. Written for exoplanet transits, and built for
defocused stars.

![Left: a synthetic image of four defocused, ring-shaped stars with their apertures drawn. Right: the resulting light curve, with a transit 1.2 per cent deep.](images/example_night.png)

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Try it
:link: quick_start
:link-type: doc

Install it, make a synthetic night with a transit in it, and process it.
:::

:::{grid-item-card} Use your own images
:link: your_images
:link-type: doc

Where to put them, and the three files that describe your camera, your stars and
your night.
:::

:::{grid-item-card} How it follows your stars
:link: centroiding
:link-type: doc

A deliberately simple method that copes with defocused stars, and when it can
fail.
:::

:::{grid-item-card} Describe a camera
:link: cameras
:link-type: doc

Four cameras are included. A new one needs one file and no code.
:::
::::

bandersnatch calibrates the images, follows the stars, measures them through
apertures of several sizes, and divides the target by the best set of comparison
stars. It is free to use and adapt under the
[BSD 3-clause licence](https://github.com/mhooton/bandersnatch/blob/main/LICENSE).
[Tell us](https://github.com/mhooton/bandersnatch/issues) if something is wrong or
unclear.

```{toctree}
:hidden:
:caption: Start here

quick_start
your_images
centroiding
```

```{toctree}
:hidden:
:caption: Reference

cameras
settings
running
stages
outputs
tools
```

```{toctree}
:hidden:
:caption: Help

troubleshooting
credits
```
