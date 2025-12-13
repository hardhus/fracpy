"""
Solvers for Fractional Differential Equations (FDEs).

This module implements numerical methods for solving fractional differential 
equations of the form D^alpha y(t) = f(t, y).
"""

import numpy as np
import warnings
from ..numeric.utils import get_gl_weights

# Try to import the compiled C++ backend
try:
    from .. import _fracpy_backend
    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False

def solve_fde(func, t_eval, y0, alpha):
    """
    Solves a Fractional Differential Equation (FDE) numerically.

    Solves the initial value problem:
        D^alpha y(t) = f(t, y)
        y(t0) = y0

    It uses an explicit Grünwald-Letnikov predictor-corrector type scheme.
    If the C++ backend is available, it accelerates the computation significantly.

    Parameters
    ----------
    func : callable
        The source function f(t, y). Must accept two arguments (t, y) and return a float.
    t_eval : np.ndarray
        Array of time points at which to solve. Must be uniformly spaced.
    y0 : float
        Initial value y(t0).
    alpha : float
        The fractional order of the derivative (0 < alpha < 2).

    Returns
    -------
    np.ndarray
        The solution array y(t) corresponding to t_eval.
    """
    # Extract time parameters assuming uniform spacing
    dt = t_eval[1] - t_eval[0]
    t_start = t_eval[0]
    t_end = t_eval[-1]
    
    # --- C++ BACKEND (FAST PATH) ---
    if BACKEND_AVAILABLE:
        try:
            # Call the C++ solver.
            # Note: pybind11 allows passing the Python function 'func' directly to C++!
            result = _fracpy_backend.solve_fde(func, t_start, t_end, dt, y0, alpha)
            
            # Convert result to NumPy array
            res_np = np.array(result)
            
            # Handle potential size mismatch due to floating point rounding in C++ loops
            # We truncate to match the expected python time array length.
            if len(res_np) > len(t_eval):
                res_np = res_np[:len(t_eval)]
            
            return res_np
            
        except Exception as e:
            # Warn the user but don't crash; fall back to Python
            warnings.warn(f"C++ Solver failed ({e}). Falling back to Python implementation.", RuntimeWarning)

    # --- PYTHON FALLBACK (SLOW PATH) ---
    return _python_fallback(func, t_eval, y0, alpha, dt)

def _python_fallback(func, t_eval, y0, alpha, dt):
    """
    Pure Python implementation of the FDE solver using the GL method.
    Used when C++ backend is unavailable or fails.
    """
    n_points = len(t_eval)
    y = np.zeros(n_points)
    y[0] = y0
    
    # Pre-calculate GL weights
    w = get_gl_weights(alpha, n_points)
    
    for n in range(1, n_points):
        # 1. Memory Term (History)
        # We use slicing and dot product for vectorized speedup in Python
        # Formula: Sum(w[k] * y[n-k])
        memory_term = np.dot(w[1:n+1], y[n-1::-1])

        # 2. Source Function
        # Explicit method uses previous step values
        f_val = func(t_eval[n-1], y[n-1])
        
        # 3. GL Update Rule
        y[n] = (f_val * (dt ** alpha)) - memory_term

    return y