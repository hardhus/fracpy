"""
Defines the abstract base class for fractional operators.
"""

from abc import ABC, abstractmethod
import numpy as np
from .exceptions import InvalidAlphaError

class FractionalOperator(ABC):
    """
    Abstract base class for all fractional derivative/integral operators.
    
    This class enforces a standard interface for any numerical implementation
    (e.g., Grünwald-Letnikov, Caputo).
    """
    
    def __init__(self, alpha: float):
        """
        Initialize the operator.

        Parameters
        ----------
        alpha : float
            The order of the derivative or integral.
            (Typically 0 < alpha < 2, but can be higher).

        Raises
        ------
        InvalidAlphaError
            If alpha is negative.
        """
        if alpha < 0:
            raise InvalidAlphaError(alpha, "Fractional order (alpha) cannot be negative.")
            
        self.alpha = alpha

    @abstractmethod
    def compute(self, y: np.ndarray, dt: float) -> np.ndarray:
        """
        Computes the fractional derivative. 
        
        Subclasses MUST implement this method specific to their algorithm.
        
        Parameters
        ----------
        y : np.ndarray
            Input data array (1D).
        dt : float
            Time step (sampling interval).
            
        Returns
        -------
        np.ndarray
            The calculated fractional derivative array.
        """
        pass

    def __call__(self, y, dt):
        """
        Allows the instance to be called like a function: op(y, dt).
        Delegates to the compute() method.
        """
        return self.compute(y, dt)