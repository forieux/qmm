"""Quadratic Majorize-Minimize optimization algorithms."""

__author__ = "François Orieux"
__copyright__ = (
    "2021-2026, François Orieux <francois.orieux@universite-paris-saclay.fr>"
)
__credits__ = ["François Orieux"]
__license__ = "GPL-3.0-or-later"
__maintainer__ = "François Orieux"
__email__ = "francois.orieux@universite-paris-saclay.fr"
__status__ = "beta"
__url__ = "https://github.com/forieux/qmm/"
__version__ = "0.20.2"
__version_info__ = tuple(int(elem) for elem in __version__.split("."))

from .losses import *
from .objectives import *
from .solvers import *
