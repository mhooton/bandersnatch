# Contributing

Questions, mistakes and ideas are welcome as
[issues](https://github.com/mhooton/quoits/issues). If a run went wrong, include the
command, the end of the log and your three files.

## Setting up

```bash
git clone https://github.com/mhooton/quoits
cd quoits
pip install -e ".[precision,test]"
```

`conda env create -f environment.yml` does the same in a new conda environment.

## Tests and documentation

```bash
python -m pytest
```

The tests process several small nights, so they take a minute or two. They also run on
every pull request, and once a week on a Mac.

```bash
pip install -r docs/requirements.txt
python -m sphinx -W -b html docs docs/_build
```

`-W` turns warnings into errors, as Read the Docs does.

## Where things are

Everything is in `src/quoits/`. `run.py` works through the stages, `instrument.py` holds
everything that depends on the camera, and `cli.py` is the `quoits` command. The
[design document](docs/instrument_abstraction.md) explains how cameras are handled. The
few scripts directly in `src/` only keep old commands working.

## Releasing

1. Set the version in `src/quoits/__init__.py`, the version and date in `CITATION.cff`,
   and date its entry in `CHANGELOG.md`.
2. Merge to `main`, then publish a GitHub release tagged `v` and the version. The
   workflow in `.github/workflows/publish.yml` uploads it to PyPI.
