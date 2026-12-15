"""The example night, the shipped configs and the README sample must work."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.table import Table

ROOT = Path(__file__).resolve().parent.parent
for folder in ("src", "examples"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import make_example_night as example  # noqa: E402
from instrument import load_instrument  # noqa: E402


def run_pipeline(config, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "src" / "run.py"), str(config), *args],
        capture_output=True, text=True, env={"MPLBACKEND": "Agg", "PATH": ""})


def test_quick_start_recovers_the_injected_transit(tmp_path):
    config = example.make_night(tmp_path)
    done = run_pipeline(config)
    assert done.returncode == 0, done.stderr[-2000:]

    star = tmp_path / "bandersnatch_runs" / "EXAMPLE_20240115" / "ExampleStar"
    assert (star / "photometry" / "plots" / "diff_flux_aper11.png").exists()
    table = Table.read(star / "photometry" / "photometry_aper11.fits")
    assert len(table) == example.N_FRAMES

    hours = np.arange(example.N_FRAMES) * example.CADENCE / 3600.0
    model = np.array([example.transit(h) for h in hours])
    flux = np.array(table["diff_flux"])
    inside, outside = model < 1 - 0.99 * example.DEPTH, model == 1
    depth = 1 - flux[inside].mean() / flux[outside].mean()
    assert depth == pytest.approx(example.DEPTH, abs=0.0015)


def test_run_without_target_coordinates_stops_before_reading_frames(tmp_path):
    config = example.make_night(tmp_path)
    targets = config.parent / "targets.yaml"
    text = targets.read_text()
    targets.write_text(re.sub(r"\n +(ra|dec):.*", "", text))
    done = run_pipeline(config)
    assert done.returncode != 0
    assert "No ra and dec in targets.yaml for: ExampleStar" in done.stderr
    assert not (tmp_path / "bandersnatch_runs" / "EXAMPLE_20240115" / "calib").exists()


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")),
                         ids=lambda p: p.stem)
def test_shipped_camera_configs_load(path):
    inst = load_instrument(path.stem, path.parent)
    assert inst.name == path.stem
    assert inst.plate_scale
    if inst.needs_barycentric_correction:
        assert inst.location is not None


def test_readme_sample_has_every_setting_the_example_uses():
    """The sample once lacked median_filter_window, which stopped the run."""
    readme = (ROOT / "README.md").read_text()
    sample = yaml.safe_load(
        re.search(r"```yaml\n(# Date configuration.*?)```", readme, re.S).group(1))
    night = yaml.safe_load(
        (ROOT / "examples" / "configs" / "20240115.yaml").read_text())
    for section, settings in night.items():
        assert set(settings) <= set(sample[section]), section
