# How it follows your stars

This is the most unusual part of bandersnatch. It was written for defocused stars,
whose images can be wide, uneven rings that are awkward to fit, so the method is
deliberately simple.

## The method

1. **You give the starting positions.** You type in the x, y positions of the target
   and comparison stars in the first image. No star catalogue, plate solution or star
   detection is involved, so none of them can go wrong.
2. **It looks at one star.** In each image it cuts out a box around where the
   tracking star started, and measures the sky in the area just outside the box.
3. **It finds the star's pixels.** It marks every pixel in the box that stands well
   clear of the sky, and keeps the largest group that touch each other. A ring is one
   group, just as a focused star is.
4. **It takes the middle of that group**, counting every pixel equally however bright
   it is. The difference from the starting position is how far the field has moved.
5. **It moves every aperture by that amount.**

The next image starts again from the original positions, not from where the star was
last found. One bad image, such as a satellite trail or a cloud, can't throw off the
ones after it.

## How well it does

On synthetic images, it found bright, even rings as well as it found focused stars:
to about 0.05 pixels.

On a night of real observations with the Isaac Newton Telescope, the stars were
about 27 pixels across and the guiding jumped by 9 pixels once. In all 226 images,
the four stars checked stayed within about 2.5 pixels of their usual place in the
aperture.

Other methods may well be more precise. This one is meant to be hard to break.

## When it can fail

**The star drifts too far.** Every image is measured from the starting position, so a
slow drift over the night counts just as much as a sudden jump. Once part of the star
leaves the box the position is wrong, and once all of it has gone the starting
position is used.

Set `boxsize`, which is half the width of the box, larger than the star's radius plus
the furthest you expect it to move.

**Another star gets in.** The largest group in the box wins, so a neighbour that is
larger, or that touches the tracking star, will pull the position away. Choose an
isolated star, and don't make the box larger than you need.

**The star is too faint.** A faint ring breaks up into pieces, and the largest piece
isn't in the middle. Choose a bright star, or lower `sky_sigma`.

**The ring is lopsided.** If one side is much brighter, the faint side can drop below
the threshold as the star dims, which shifts the position slightly. In a synthetic
test with a strongly lopsided ring the shift was about half a pixel for a bright star
and just over one pixel for a star ten times fainter.

**The field rotates.** Only movement in x and y is followed, so stars far from the
tracking star will wander from their apertures.

## Checking it worked

In `centroiding/plots/`, `xc_star_0.png` and `yc_star_0.png` should show a steady
drift with small scatter. Sudden spikes, or a return to exactly the starting value,
mean that the star was lost. `poststamps_0.fits` holds the target's cutout from every
image, so you can step through them and look.

## The settings

These are in the night's file, under `centroid_settings`:

| Setting | What it does |
|---|---|
| `star0_positions` | each target's position in this night's first image |
| `boxsize` | half the width of the box, in pixels |
| `sky_sigma` | how far above the sky a pixel must be, in standard deviations |
| `clip_centroid`, `nlimit_centroid` | how outliers are rejected when measuring the sky |
| `flux_above_value` | used for one of the diagnostic plots only |
| `mask_centroid_pixels` | blanks the stars in the saved cutouts; doesn't affect the photometry |
