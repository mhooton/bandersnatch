"""Sphinx configuration for the quoits documentation."""

import os

project = "quoits"
author = "Matthew Hooton"
copyright = "2026, Matthew Hooton"

extensions = ["myst_parser", "sphinx_copybutton", "sphinx_design"]
myst_enable_extensions = ["colon_fence"]
myst_heading_anchors = 3            # so pages can link to each other's headings
# instrument_abstraction.md is the design document for developers, read on GitHub.
exclude_patterns = ["_build", "instrument_abstraction.md"]

html_theme = "pydata_sphinx_theme"
html_title = "quoits"
html_context = {
    "github_user": "mhooton",
    "github_repo": "quoits",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": "auto",         # follow the reader's own light or dark setting
}
html_theme_options = {
    "logo": {"text": "quoits", "image_light": "_static/logo.svg",
             "image_dark": "_static/logo.svg", "alt_text": "quoits"},
    "github_url": "https://github.com/mhooton/quoits",
    "use_edit_page_button": True,
    "navbar_center": [],            # the sidebar lists the pages instead
    "show_toc_level": 2,
    "footer_start": ["copyright"],
    "footer_end": [],
    "pygments_light_style": "a11y-high-contrast-light",
    "pygments_dark_style": "a11y-high-contrast-dark",
}
html_sidebars = {"**": ["pages.html"]}
templates_path = ["_templates"]
html_static_path = ["_static"]
html_favicon = "_static/logo_small.svg"
html_css_files = ["custom.css"]
html_show_sourcelink = False
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
