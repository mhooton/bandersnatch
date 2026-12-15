"""The batch script, run on the example night."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(ROOT / "examples"))

import make_example_night as example  # noqa: E402

QUICK = ["--aper-min", "11", "--aper-max", "11", "--no-run-analysis"]


@pytest.fixture
def batch(tmp_path):
    """Two nights, the second with no images, and a way to run the script."""
    topdir = tmp_path / "night"
    config = example.make_night(topdir)
    missing = config.read_text().replace('"20240115"', '"20240116"')
    (config.parent / "20240116.yaml").write_text(missing)

    # The script calls python3, which must be the one running the tests.
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "python3").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (tools / "python3").chmod(0o755)
    env = {**os.environ, "MPLBACKEND": "Agg",
           "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}

    def run(*args, timeout=180):
        done = subprocess.run(
            ["bash", "batch_run.sh", "--topdir", str(topdir), *args],
            cwd=ROOT / "src", env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=timeout)
        return done.returncode, done.stdout + done.stderr

    run.topdir = topdir
    return run


def light_curve(topdir):
    return Table.read(topdir / "bandersnatch_runs" / "EXAMPLE_20240115" /
                      "ExampleStar" / "photometry" / "photometry_aper11.fits")


def statuses(topdir):
    folder = topdir / "bandersnatch_runs" / "batch_runs"
    return {p.stem: p.read_text().strip() for p in folder.glob("*/*.status")}


def test_one_night_with_no_options(batch):
    """The bash that comes with macOS stopped on the empty list of options."""
    code, output = batch("20240115.yaml")
    assert code == 0, output[-2000:]
    assert len(light_curve(batch.topdir)) == example.N_FRAMES


def test_auto_discover_finds_the_nights_and_nothing_else(batch):
    code, output = batch("--auto-discover", "--dry-run")
    assert code == 0, output[-2000:]
    found = {Path(line.strip(" -")).name for line in output.splitlines()
             if line.startswith("  - ")}
    assert found == {"20240115.yaml", "20240116.yaml"}


@pytest.mark.parametrize("order", [("20240115", "20240116"),
                                   ("20240116", "20240115")])
def test_staged_mode_finishes_when_a_night_fails(batch, tmp_path, order):
    """It once waited forever for the results of a night that had failed."""
    staging = tmp_path / "staging"
    code, output = batch("--staged", "--staging-dir", str(staging), *QUICK,
                         *(f"{night}.yaml" for night in order))
    assert statuses(batch.topdir) == {"20240115": "SUCCESS", "20240116": "FAILED"}, output[-3000:]
    assert code != 0
    table = light_curve(batch.topdir)
    assert len(table) == example.N_FRAMES
    assert np.median(table["sky"]) == pytest.approx(example.SKY, rel=0.1)
    assert not (staging / "20240115").exists()
