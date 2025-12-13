"""
Solvers for Fractional Differential Equations (FDEs).
Includes numerical methods for solving D^alpha y(t) = f(t, y).
"""

from .fde_solver import solve_fde

__all__ = [
    "solve_fde"
]