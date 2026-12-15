"""Repeating part of a run must measure the same images as the full run did."""

import shutil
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

CALIBRATIONS_DONE = ["--no-make-lists", "--no-make-bias", "--no-make-dark",
                     "--no-make-flat"]
PHOTOMETRY_ONLY = CALIBRATIONS_DONE + ["--no-reduce-science", "--no-centroid",
                                       "--no-run-analysis"]


def run_pipeline(config, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "src" / "run.py"), str(config), *args],
        capture_output=True, text=True, env={"MPLBACKEND": "Agg", "PATH": ""})


def star_folder(topdir):
    return topdir / "bandersnatch_runs" / "EXAMPLE_20240115" / "ExampleStar"


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A night processed the normal way, which keeps no calibrated images."""
    topdir = tmp_path_factory.mktemp("night")
    config = example.make_night(topdir)
    done = run_pipeline(config, "--no-run-analysis")
    assert done.returncode == 0, done.stderr[-2000:]
    assert not (star_folder(topdir) / "1").exists()
    return topdir


def copy_of(finished, tmp_path):
    """The example names its folder by absolute path, so redirect the copy."""
    topdir = tmp_path / "copy"
    shutil.copytree(finished, topdir)
    config = topdir / "bandersnatch_runs" / "configs" / "20240115.yaml"
    config.write_text(config.read_text().replace(str(finished), str(topdir)))
    return topdir, config


def assert_same(a, b):
    for radius in (9, 11):
        one = Table.read(a / "photometry" / f"photometry_aper{radius}.fits")
        two = Table.read(b / "photometry" / f"photometry_aper{radius}.fits")
        for column in ("BJD", "flux", "flux_err", "sky", "diff_flux"):
            assert np.array_equal(one[column], two[column]), (radius, column)


def test_photometry_alone_after_a_normal_run(finished, tmp_path):
    """It once measured the raw images, bias level and all."""
    topdir, config = copy_of(finished, tmp_path)
    shutil.rmtree(star_folder(topdir) / "photometry")
    done = run_pipeline(config, *PHOTOMETRY_ONLY)
    assert done.returncode == 0, done.stderr[-2000:]
    assert_same(star_folder(finished), star_folder(topdir))


def test_new_apertures_after_a_normal_run(finished, tmp_path):
    topdir, config = copy_of(finished, tmp_path)
    done = run_pipeline(config, *PHOTOMETRY_ONLY, "--aper-min", "15",
                        "--aper-max", "16")
    assert done.returncode == 0, done.stderr[-2000:]
    sky = Table.read(star_folder(topdir) / "photometry" / "photometry_aper15.fits")["sky"]
    assert np.median(sky) == pytest.approx(example.SKY, rel=0.1)


def test_photometry_alone_when_the_images_were_kept(finished, tmp_path):
    topdir, config = copy_of(finished, tmp_path)
    done = run_pipeline(config, *CALIBRATIONS_DONE, "--no-photometry",
                        "--no-run-analysis")
    assert done.returncode == 0, done.stderr[-2000:]
    assert (star_folder(topdir) / "1" / "procscience_000.fits").exists()
    shutil.rmtree(star_folder(topdir) / "photometry")
    done = run_pipeline(config, *PHOTOMETRY_ONLY)
    assert done.returncode == 0, done.stderr[-2000:]
    flux = [Table.read(star_folder(t) / "photometry" / "photometry_aper11.fits")["flux"]
            for t in (finished, topdir)]
    assert np.allclose(flux[0], flux[1], rtol=1e-6)


def test_centroiding_alone_explains_what_is_missing(finished, tmp_path):
    topdir, config = copy_of(finished, tmp_path)
    done = run_pipeline(config, *CALIBRATIONS_DONE, "--no-reduce-science",
                        "--boxsize", "25")
    assert done.returncode != 0
    assert "Leave to_reduce_science_images on" in done.stderr


def test_topdir_can_be_overridden(finished, tmp_path):
    topdir, config = copy_of(finished, tmp_path)
    elsewhere = tmp_path / "elsewhere"
    done = run_pipeline(config, "--topdir", str(elsewhere), "--print-paths")
    assert f"OUTDIR={elsewhere}/bandersnatch_runs/EXAMPLE_20240115" in done.stdout
