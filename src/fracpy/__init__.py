"""
FracPy: High-Performance Fractional Calculus Library.

This is the top-level package for FracPy. It exposes the primary user-facing
functions and classes, allowing for easy access to numerical and symbolic 
fractional calculus tools.
"""

# Library Version
__version__ = "0.1.0"

# Expose API functions
from .api import diff, diff_symbolic

# Expose Core Classes
from .numeric.grunwald_letnikov import GLDerivative
from .numeric.caputo import CaputoDerivative
from .solvers.fde_solver import solve_fde

# Define what gets imported with 'from fracpy import *'
__all__ = [
    "diff",
    "diff_symbolic",
    "GLDerivative",
    "CaputoDerivative",
    "solve_fde"
]