# When something goes wrong

The log is the place to start. It is in `logs/` in the run's folder. `--verbose` adds
more detail.

```bash
grep -E "ERROR|WARNING" /path/to/topdir/quoits_runs/MYCAMERA_20260314/logs/*.log
```

## "No ra and dec in targets.yaml"

Your camera's times need the barycentric correction, which depends on where the target
is. Add `ra` and `dec` to its entry, [in quotes](settings.md#targetsyaml).

## "has no observatory position"

The same correction needs the observatory. Add `observatory` to the
[camera file](cameras.md).

## "no time keyword found"

Your camera file doesn't say which header keyword holds the time, so quoits
looked for `BJD-OBS`. Add [a `time` line](cameras.md#time).

## "Targets specified in star0_positions not found in file system"

The name in the night's file isn't one the images have. Names come from the `OBJECT`
keyword, with spaces replaced by `--`. To see what was found:

```bash
ls /path/to/topdir/quoits_runs/MYCAMERA_20260314/calib/*_image_*.list
```

A target with fewer than five images is left out.

## "No suitable target configuration found"

`targets.yaml` has no entry for the target, or they all have a `start_date` after the
night.

## "No flat field files or master flats config found"

There were no flats for this night or the 30 before. Check that the
[camera file](cameras.md#frame-types) recognises them, or
[borrow one](settings.md#borrowing-flats-from-another-night). If your images are
[already calibrated](your_images.md#if-your-images-are-already-calibrated), switch the
calibration stages off.

## "No images were successfully processed"

Every image failed, usually for the same reason. Look at the errors just above it in the
log. Common causes are a missing calibration and a `hdu` that points at the wrong part
of the file.

## The stars weren't followed

See [when it can fail](centroiding.md#when-it-can-fail).

## The light curve is noisy

- Look at `centroiding/plots/` first. If the positions jump, the light will too.
- Compare apertures in `differential_summary.txt`. For defocused stars the aperture must
  take in the whole ring.
- Check that `SKYRAD_inner` is outside the star's light.
- Look at each comparison star's own plot, and remove any that vary or are close to
  saturation.

## Coming from bandersnatch

quoits is the same program under a new name.

- **Folders.** A `topdir` with a `bandersnatch_runs` folder goes on using it. New ones
  get `quoits_runs`. If a `topdir` has both, `quoits_runs` is used, so don't make one
  beside an old folder unless you mean to start afresh.
- **Installing.** `pip install quoits` gives you one command, `quoits`, that runs
  everything from any folder. In a copy of the repository, `python src/run.py` and
  `src/batch_run.sh` still work, in the environment you already have.
- **The repository** has moved to `github.com/mhooton/quoits`. Old links and `git pull`
  follow it there.
- **Results** from before December 2026 may change slightly if you run them again,
  because of fixes to how apertures are centred. Cameras whose times aren't already
  barycentric now need each target's `ra` and `dec`.

## Still stuck?

[Open an issue](https://github.com/mhooton/quoits/issues) with the command you ran,
the end of the log, and your three files.
