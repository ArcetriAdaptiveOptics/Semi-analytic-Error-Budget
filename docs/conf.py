"""Sphinx configuration of the Semi-analytic Error Budget documentation."""
import os
import sys

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _ROOT)

project = 'Semi-analytic Error Budget'
author = 'Greta Benigni, INAF Arcetri Adaptive Optics group'
copyright = '2026, ' + author

with open(os.path.join(_ROOT, 'pyproject.toml'), 'rb') as f:
    release = tomllib.load(f)['project']['version']
version = release

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx_rtd_theme',
]

# Avoid listing dataclass attributes twice (docstring and class members)
napoleon_use_ivar = True

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']
master_doc = 'index'
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_css_files = ['custom.css']
