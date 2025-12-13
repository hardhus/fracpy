"""
Caputo fractional derivative implementation.

This module provides the CaputoDerivative class, which utilizes the L1 numerical
approximation scheme. It supports automatic C++ backend acceleration.
"""

import numpy as np
import math
from ..core.operator import FractionalOperator
from .utils import get_l1_weights

# Try to import the C++ backend
try:
    from .. import _fracpy_backend
    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False

class CaputoDerivative(FractionalOperator):
    """
    Caputo Fractional Derivative Operator.

    This class computes the fractional derivative according to the Caputo definition.
    It uses the L1 approximation method (finite difference followed by convolution).

    Parameters
    ----------
    alpha : float
        The order of the derivative (typically 0 < alpha < 2).
    backend : str, optional
        Execution backend strategy. Options:
        - 'auto' (default): Use C++ if available, otherwise Python.
        - 'cpp': Force C++ implementation (raises error if missing).
        - 'python': Force pure Python implementation.
    """
    
    def __init__(self, alpha: float, backend: str = 'auto'):
        super().__init__(alpha)
        
        self._cpp_engine = None
        
        # Determine which backend to use
        use_cpp = False
        if backend == 'auto':
            use_cpp = BACKEND_AVAILABLE
        elif backend == 'cpp':
            if not BACKEND_AVAILABLE:
                raise RuntimeError("C++ backend requested but not available.")
            use_cpp = True
        elif backend == 'python':
            use_cpp = False
        else:
            raise ValueError(f"Invalid backend: '{backend}'. Options: 'auto', 'cpp', 'python'.")

        # Initialize C++ engine if selected
        if use_cpp:
            self._cpp_engine = _fracpy_backend.CaputoSolverCPP(alpha)

    def compute(self, y: np.ndarray, dt: float) -> np.ndarray:
        """
        Computes the Caputo derivative of the input array.

        Parameters
        ----------
        y : np.ndarray
            Input signal array (1D).
        dt : float
            Time step (sampling interval).

        Returns
        -------
        np.ndarray
            The calculated fractional derivative.
        """
        # Ensure input is float64 for C++ compatibility
        y = np.array(y, dtype=np.float64)
        
        # Use C++ backend if initialized
        if self._cpp_engine:
            return np.array(self._cpp_engine.compute(y, dt))
        
        # Fallback to Python implementation
        return self._python_fallback(y, dt)

    def _python_fallback(self, y, dt):
        """
        Pure Python implementation using NumPy (L1 Method).
        Used when C++ backend is unavailable or backend='python' is selected.
        """
        n = len(y)
        if n < 2: 
            return np.zeros_like(y)
        
        # Step 1: Finite difference (approximation of first derivative)
        dy = np.diff(y)
        
        # Step 2: Calculate L1 weights
        weights = get_l1_weights(self.alpha, len(dy))
        
        # Step 3: Convolution
        # We use full convolution and slice the relevant part
        conv_result = np.convolve(dy, weights, mode='full')[:len(dy)]
        
        # Step 4: Pad result to match input length (lost 1 point due to diff)
        # Caputo derivative matches the input size by padding the first element.
        result = np.pad(conv_result, (1, 0), mode='constant', constant_values=0)
        
        # Step 5: Scaling factor (Gamma function)
        gamma_val = math.gamma(2 - self.alpha)
        scale = 1 / ((dt ** self.alpha) * gamma_val)
        
        return result * scale