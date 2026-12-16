"""The example night, the shipped configs and the docs must work."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quoits import example  # noqa: E402
from quoits.instrument import load_instrument  # noqa: E402


def run_pipeline(config, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "src" / "run.py"), str(config), *args],
        capture_output=True, text=True, env={"MPLBACKEND": "Agg", "PATH": ""})


def test_quick_start_recovers_the_injected_transit(tmp_path):
    config = example.make_night(tmp_path)
    done = run_pipeline(config)
    assert done.returncode == 0, done.stderr[-2000:]

    star = tmp_path / "quoits_runs" / "EXAMPLE_20240115" / "ExampleStar"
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
    assert not (tmp_path / "quoits_runs" / "EXAMPLE_20240115" / "calib").exists()


@pytest.mark.parametrize("path", sorted((ROOT / "src" / "quoits" / "cameras").glob("*.yaml")),
                         ids=lambda p: p.stem)
def test_shipped_camera_configs_load(path):
    inst = load_instrument(path.stem, path.parent)
    assert inst.name == path.stem
    assert inst.plate_scale
    if inst.needs_barycentric_correction:
        assert inst.location is not None


def test_links_to_this_repository_and_its_docs_exist():
    """PyPI shows the README too, so its links have to be whole addresses."""
    readme = (ROOT / "README.md").read_text()
    assert re.findall(r"\]\((?!https?://|#)[^)]+", readme) == []

    pages = re.findall(r"quoits\.readthedocs\.io/en/latest/(\w+)\.html", readme)
    assert len(pages) > 10
    names = [f"docs/{page}.md" for page in pages]
    for path in [ROOT / "README.md", ROOT / "CHANGELOG.md", *ROOT.glob("docs/*.md")]:
        names += re.findall(r"mhooton/quoits/(?:(?:blob|tree)/)?main/([^)\s\"]+)",
                            path.read_text())
    assert [name for name in names if not (ROOT / name).exists()] == []


def test_documented_command_line_options_exist():
    """Every option the docs give for run.py is one it accepts."""
    text = (ROOT / "docs" / "running.md").read_text()
    night = text.split("## Many nights")[0]
    accepted = subprocess.run(
        [sys.executable, str(ROOT / "src" / "run.py"), "--help"],
        capture_output=True, text=True).stdout
    for option in set(re.findall(r"--[a-z][a-z-]+", night)):
        assert re.search(re.escape(option) + r"\b", accepted), option
