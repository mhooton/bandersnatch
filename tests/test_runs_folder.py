"""quoits was called bandersnatch, and folders from then must keep working."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for folder in ("src", "examples"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import make_example_night as example  # noqa: E402
from utils import runs_dir  # noqa: E402


@pytest.mark.parametrize("existing,used", [
    ([], "quoits_runs"),
    (["quoits_runs"], "quoits_runs"),
    (["bandersnatch_runs"], "bandersnatch_runs"),
    (["bandersnatch_runs", "quoits_runs"], "quoits_runs"),
])
def test_which_folder_is_used(tmp_path, existing, used):
    for name in existing:
        (tmp_path / name).mkdir()
    assert runs_dir(tmp_path) == tmp_path / used


@pytest.fixture
def old_night(tmp_path):
    config = example.make_night(tmp_path)
    (tmp_path / "quoits_runs").rename(tmp_path / "bandersnatch_runs")
    return tmp_path, tmp_path / "bandersnatch_runs" / "configs" / config.name


def test_a_run_goes_on_using_the_old_folder(old_night):
    topdir, config = old_night
    done = subprocess.run(
        [sys.executable, str(ROOT / "src" / "run.py"), str(config), "--print-paths"],
        capture_output=True, text=True)
    assert f"OUTDIR={topdir}/bandersnatch_runs/EXAMPLE_20240115\n" in done.stdout


def test_the_batch_script_goes_on_using_the_old_folder(old_night):
    topdir, config = old_night
    done = subprocess.run(
        ["bash", "batch_run.sh", "--topdir", str(topdir), "--auto-discover", "--dry-run"],
        cwd=ROOT / "src", capture_output=True, text=True, stdin=subprocess.DEVNULL,
        env={**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"})
    assert str(config) in done.stdout, done.stdout + done.stderr
    assert not (topdir / "quoits_runs").exists()
