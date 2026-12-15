"""The quoits command, and the old commands it replaced."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quoits import __version__, cli, example  # noqa: E402

ENV = {**os.environ, "MPLBACKEND": "Agg", "PYTHONPATH": str(ROOT / "src"),
       "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}


def quoits(*args, **kw):
    return subprocess.run([sys.executable, "-m", "quoits", *map(str, args)],
                          capture_output=True, text=True, env=ENV,
                          stdin=subprocess.DEVNULL, **kw)


def test_help_lists_every_command():
    done = quoits("--help")
    assert done.returncode == 0
    assert all(f"  {name} " in done.stdout for name in cli.COMMANDS)


def test_unknown_command_is_an_error():
    done = quoits("rnu")
    assert done.returncode == 2
    assert "no command called 'rnu'" in done.stderr


@pytest.mark.parametrize("command", ["run", "example", "plot", "juliet", "batch"])
def test_each_command_has_help_under_its_own_name(command):
    done = quoits(command, "--help")
    assert done.returncode == 0, done.stderr
    assert f"quoits {command}" in done.stdout


def test_version_matches_the_changelog():
    assert quoits("--version").stdout == f"quoits {__version__}\n"
    newest = re.search(r"^## (\S+)", (ROOT / "CHANGELOG.md").read_text(), re.M)[1]
    assert newest == __version__


def test_included_cameras_can_be_listed_and_printed():
    listed = quoits("cameras").stdout
    assert all(name in listed for name in ("WFC", "SINISTRO", "SPIRIT", "Io_ANDOR"))
    printed = quoits("cameras", "WFC").stdout
    assert printed == (ROOT / "src/quoits/cameras/WFC.yaml").read_text()
    assert quoits("cameras", "NOPE").returncode == 2


@pytest.fixture
def wfc_night(tmp_path):
    """The example's night, but naming a camera that comes with quoits."""
    config = example.make_night(tmp_path)
    config.write_text(config.read_text().replace('"EXAMPLE"', '"WFC"'))
    return config


def test_an_included_camera_needs_no_file(wfc_night):
    done = quoits("run", wfc_night, "--print-paths")
    assert "INST=WFC\nDETECTOR=CCD4" in done.stdout, done.stderr


def test_your_own_file_is_used_before_the_included_one(wfc_night):
    text = quoits("cameras", "WFC").stdout
    (wfc_night.parent / "WFC.yaml").write_text(
        text.replace("default_detector: CCD4", "default_detector: CCD2"))
    assert "DETECTOR=CCD2" in quoits("run", wfc_night, "--print-paths").stdout


def test_a_camera_with_no_file_says_which_are_included(wfc_night):
    wfc_night.write_text(wfc_night.read_text().replace('"WFC"', '"NOPE"'))
    done = quoits("run", wfc_night, "--print-paths")
    assert done.returncode != 0
    assert "Cameras that need no file: Io_ANDOR, SINISTRO, SPIRIT, WFC" in done.stdout


def test_old_commands_still_work(tmp_path):
    """As used from a copy of the repository, without installing anything."""
    config = example.make_night(tmp_path)
    env = {k: v for k, v in ENV.items() if k != "PYTHONPATH"}
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "python3").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (tools / "python3").chmod(0o755)
    env["PATH"] = f"{tools}{os.pathsep}{env['PATH']}"

    done = subprocess.run([sys.executable, "src/run.py", str(config), "--print-paths"],
                          cwd=ROOT, env=env, capture_output=True, text=True)
    assert "INST=EXAMPLE" in done.stdout, done.stderr
    done = subprocess.run(["./batch_run.sh", "--topdir", str(tmp_path), "--no-run-analysis",
                           "--aper-min", "11", "--aper-max", "11", config.name],
                          cwd=ROOT / "src", env=env, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL)
    assert done.returncode == 0, done.stdout + done.stderr
