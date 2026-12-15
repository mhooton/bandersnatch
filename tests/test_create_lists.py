"""Tests for the list files that pass frames between stages."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quoits.create_lists import write_file_list  # noqa: E402


def test_one_path_per_line_in_the_calib_folder(tmp_path):
    write_file_list(["/raw/a 1.fits", "/raw/b.fits"], "1_image_TOI 161.list", tmp_path)
    written = tmp_path / "calib" / "1_image_TOI--161.list"
    assert written.read_text() == "/raw/a 1.fits\n/raw/b.fits\n"


def test_replaces_an_earlier_list_and_allows_an_empty_one(tmp_path):
    write_file_list(["/raw/a.fits"], "1_bias.list", tmp_path)
    write_file_list([], "1_bias.list", tmp_path)
    assert (tmp_path / "calib" / "1_bias.list").read_text() == ""
