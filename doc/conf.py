"""Configuration file for the Sphinx documentation builder.

For the full list of built-in configuration values, see the documentation:
https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

__authors__ = ('Michele Riva (@michele-riva)',)
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__created__ = '2026-12-15'
__license__ = 'GPLv3+'

import tomllib
from pathlib import Path

# Read the version from pyproject.toml rather than importing
# viperleed_jax: the import needs JAX and all the other dependencies
# installed, which the documentation build does not need otherwise.
_PYPROJECT = Path(__file__).resolve().parents[1] / 'pyproject.toml'
with _PYPROJECT.open('rb') as _file:
    _PROJECT_METADATA = tomllib.load(_file)['project']


# -- Project information ------------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'viperleed-jax'
copyright = '%Y, ViPErLEED developers'  # noqa: A001
author = 'ViPErLEED developers'
release = _PROJECT_METADATA['version']


# -- General configuration ----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx_rtd_theme',  # HTML theme
    'sphinx.ext.intersphinx',  # For linking to other docs
    'sphinxcontrib.bibtex',  # To use .bib files for bibliography
]

source_suffix = '.rst'

numfig = True  # enumerate figures

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# Refer to the main ViPErLEED documentation with, e.g.,
# :ref:`viperleed:parameters`. Find the available targets with
#   python -m sphinx.ext.intersphinx https://www.viperleed.org/stable/objects.inv
intersphinx_mapping = {
    'viperleed': ('https://www.viperleed.org/stable/', None),
}

# Same style of citations as in the main ViPErLEED documentation
bibtex_bibfiles = [
    '../CITATION.bib',  # The viperleed-jax paper
    'references.bib',
]
bibtex_default_style = 'unsrt'  # use numbers
bibtex_reference_style = 'label'  # use numbers in text too


# -- Options for HTML output --------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# Same look as the main ViPErLEED documentation
html_theme = 'sphinx_rtd_theme'

html_favicon = '_static/favicon.ico'
html_logo = '_static/viperleed_logo_oneline.svg'
html_static_path = ['_static']

# RTD theme specific
html_theme_options = {
    'logo_only': False,  # Show also the project name, above the logo
    'prev_next_buttons_location': 'both',
    'style_external_links': True,
    # Toc options
    'collapse_navigation': True,
    'sticky_navigation': True,
    'includehidden': True,  # Parameter pages are in a hidden toctree
}

html_css_files = [
    'css/theme_overrides.css',
]


# -- Options for LaTeX output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/latex.html

latex_engine = 'xelatex'
latex_show_urls = 'inline'
latex_elements = {
    'papersize': 'a4paper',
}
