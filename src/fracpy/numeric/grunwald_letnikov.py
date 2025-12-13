"""
Grünwald-Letnikov fractional derivative implementation.

This module provides the GLDerivative class, implementing the standard 
Grünwald-Letnikov definition. It supports automatic acceleration via 
a C++ backend.
"""

import numpy as np
from ..core.operator import FractionalOperator
from .utils import get_gl_weights

# Try to import the compiled C++ backend
try:
    from .. import _fracpy_backend
    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False

class GLDerivative(FractionalOperator):
    """
    Grünwald-Letnikov (GL) Fractional Derivative Operator.

    This class provides a high-performance implementation of the GL method.
    It automatically detects if the compiled C++ backend is available to 
    accelerate computations significantly.

    Parameters
    ----------
    alpha : float
        The order of the derivative (typically 0 < alpha < 2).
    backend : str, optional
        Computation backend strategy. Options:
        - 'auto' (default): Use C++ if available, fallback to Python.
        - 'cpp': Force C++ backend (raises error if unavailable).
        - 'python': Force pure Python implementation (slower).

    Examples
    --------
    >>> import numpy as np
    >>> from fracpy import GLDerivative
    >>> model = GLDerivative(alpha=0.5)
    >>> y = np.array([1.0, 2.0, 3.0])
    >>> result = model(y, dt=0.1)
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
            self._cpp_engine = _fracpy_backend.GLSolverCPP(alpha)

    def compute(self, y: np.ndarray, dt: float) -> np.ndarray:
        """
        Computes the GL fractional derivative.

        Parameters
        ----------
        y : np.ndarray
            Input signal array (1D).
        dt : float
            Time step (sampling interval).

        Returns
        -------
        np.ndarray
            The calculated fractional derivative array.
        """
        # Ensure input is float64 for C++ compatibility
        y = np.array(y, dtype=np.float64)
        
        # Use C++ backend if initialized
        if self._cpp_engine:
            return np.array(self._cpp_engine.compute(y, dt))
        
        # Fallback to pure Python implementation
        return self._python_fallback(y, dt)

    def _python_fallback(self, y, dt):
        """
        Pure Python implementation using NumPy convolution.
        Used when C++ backend is unavailable or backend='python' is selected.
        """
        n = len(y)
        
        # Calculate memory weights
        weights = get_gl_weights(self.alpha, n)
        
        # Perform convolution (Full mode, then trimmed)
        result = np.convolve(y, weights, mode='full')[:n]
        
        # Scale by time step
        return result / (dt ** self.alpha)