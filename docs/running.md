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

To try different apertures, or change the stars or the box size, reuse the
calibrations from the first run and repeat the rest:

```bash
python src/run.py 20260314.yaml \
  --skip-existing-bias --skip-existing-dark --skip-existing-flat \
  --aper-min 5 --aper-max 20
```

Light curves from aperture sizes you no longer ask for stay in the folder from the
earlier run.

:::{warning}
Don't switch off `to_reduce_science_images` to repeat only the photometry. After a
normal run the calibrated images aren't kept, so the photometry is measured from the
raw ones and replaces your good results without an error.
:::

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
./batch_run.sh --topdir /path/to/topdir --list march.txt --run-analysis
```

You can also name the nights directly in place of `--list march.txt`. With the bash
that comes with macOS, the script needs at least one processing option, which is why
`--run-analysis` is there.

| Option | What it does |
|---|---|
| `--dry-run` | checks the files without processing anything |
| `--parallel 2` | runs two nights at once |
| `--timeout 3600` | gives up on a night after this many seconds; the default is two hours |
| `--skip-existing-bias` and similar, `--boxsize`, `--aper-min`, `--aper-max` | passed on to every night |

Each batch gets a folder in `bandersnatch_runs/batch_runs/` with a summary and a log
for each night.
