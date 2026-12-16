"""CITATION.cff has to be changed by hand at each release, so check that it was."""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quoits import __version__  # noqa: E402

CITATION = yaml.safe_load((ROOT / "CITATION.cff").read_text())


def test_citation_is_for_this_version():
    assert CITATION["version"] == __version__


def test_citation_has_the_date_in_the_changelog():
    released = CITATION["date-released"]
    entry = f"## {__version__}\n\n{released.day} {released:%B %Y}\n"
    assert entry in (ROOT / "CHANGELOG.md").read_text()
