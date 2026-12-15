# Running it

## One night

```bash
python src/run.py /path/to/topdir/bandersnatch_runs/configs/20260314.yaml
```

Results go in `bandersnatch_runs/{INSTRUMENT}_{YYYYMMDD}/`. If the night's file is in
your home folder's `bandersnatch_runs/configs/`, its name alone is enough.

A run does each [stage](stages.md) that is switched on under `processing_flags` in the
night's file.

## Running it again

To try different apertures or sky sizes, repeat only the photometry:

```bash
python src/run.py 20260314.yaml \
  --no-make-lists --no-make-bias --no-make-dark --no-make-flat \
  --no-reduce-science --no-centroid \
  --aper-min 5 --aper-max 20
```

The calibrated images aren't kept after a normal run, so the raw ones are calibrated
again as they are measured. The results are the same as a full run would give.

If you change the star positions, the tracking star or the box size, the stars have to
be followed again too. Reuse the master calibrations and repeat the rest:

```bash
python src/run.py 20260314.yaml \
  --skip-existing-bias --skip-existing-dark --skip-existing-flat
```

Either way, light curves from aperture sizes you no longer ask for stay in the folder
from the earlier run.

To redo only the plots and the noise estimates, leaving the measurements alone:

```bash
python src/run.py 20260314.yaml \
  --no-make-lists --no-make-bias --no-make-dark --no-make-flat \
  --no-reduce-science --no-centroid --no-photometry --run-analysis
```

To make the calibrations and stop there:

```bash
python src/run.py 20260314.yaml \
  --no-reduce-science --no-centroid --no-photometry --no-run-analysis
```

## Changing a setting for one run

Options on the command line override the files. The most useful are:

| Option | What it changes |
|---|---|
| `--detector CCD2` | which chip to process |
| `--boxsize 25` | `boxsize` |
| `--aper-min 3`, `--aper-max 20` | the range of apertures |
| `--date`, `--inst`, `--run` | the night, camera or run label |
| `--topdir /another/folder` | `topdir`, where images are read from and results go |
| `--verbose`, `--quiet` | how much is printed |
| `--log-file my.log`, `--console-only` | where the log goes |

Every stage has a pair of options to switch it on or off, such as `--centroid` and
`--no-centroid`. `python src/run.py --help` lists them all.

## Many nights

`src/batch_run.sh` runs a list of nights one after another and carries on if one
fails. Put their file names in a text file in `bandersnatch_runs/configs/`, one to a
line:

```text
20260314.yaml
20260315.yaml
20260317.yaml
```

Then:

```bash
cd src
./batch_run.sh --topdir /path/to/topdir --list march.txt
```

In place of `--list march.txt` you can name the nights directly, or use
`--auto-discover` to run every night's file in the folder.

| Option | What it does |
|---|---|
| `--dry-run` | checks the files without processing anything |
| `--parallel 2` | runs two nights at once |
| `--timeout 3600` | gives up on a night after this many seconds; the default is two hours |
| `--skip-existing-bias` and similar, `--boxsize`, `--aper-min`, `--aper-max` | passed on to every night |

Each batch gets a folder in `bandersnatch_runs/batch_runs/` with a summary and a log
for each night.

### When your images are on slow storage

If the images are on a network drive, `--staged` copies each night to a faster disk,
processes it there, and copies the results back. While one night is being processed
the next is being copied.

```bash
./batch_run.sh --topdir /path/to/topdir --list march.txt \
  --staged --staging-dir /fast/disk
```

- A night whose copy takes longer than ten minutes is skipped. Allow longer with
  `--max-retries`, which is in minutes unless you change `--retry-interval`.
- Only that night's images are copied, so calibrations can't be borrowed from the
  nights before. Use [`master_flats.yaml`](settings.md#borrowing-flats-from-another-night)
  or name the files in the night's settings.
- The results record where the images were on the fast disk, so you can't repeat only
  the photometry afterwards. Run the night again in full.
