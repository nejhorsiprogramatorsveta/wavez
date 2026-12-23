"""
wavez: simulation of light in multimode graded-index (GRIN) fibres.

All lengths are in micrometres. Plotting functions live in :mod:`wavez.plotting`, which is
imported separately.
"""
from importlib.metadata import version

from wavez import fields
from wavez.modes import CalculateFibreModes, HG_mode, LG_mode, LG_radial
from wavez.propagation import OperatorPropagation, to_cartesian, to_circular

__version__ = version("wavez")

__all__ = [
    "CalculateFibreModes",
    "HG_mode",
    "LG_mode",
    "LG_radial",
    "OperatorPropagation",
    "fields",
    "to_cartesian",
    "to_circular",
]
