"""
Core module of FracPy.

This module exposes the fundamental abstract base classes and 
custom exception types used throughout the library.
"""

from .operator import FractionalOperator
from .exceptions import FracPyError, InvalidAlphaError, DimensionError, MethodError

__all__ = [
    "FractionalOperator",
    "FracPyError",
    "InvalidAlphaError",
    "DimensionError",
    "MethodError"
]