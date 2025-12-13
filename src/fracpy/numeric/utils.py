"""
Utility functions for numerical fractional calculus.

This module contains helper functions for calculating weights used in
Grünwald-Letnikov and L1 (Caputo) algorithms, as well as signal generation utilities.
"""

import numpy as np

def get_gl_weights(alpha: float, n_points: int) -> np.ndarray:
    """
    Calculates the Grünwald-Letnikov memory weights recursively.

    Formula:
        w[0] = 1
        w[k] = w[k-1] * (1 - (alpha + 1) / k)

    Parameters
    ----------
    alpha : float
        The fractional order.
    n_points : int
        Number of weights to generate (length of the time series).

    Returns
    -------
    np.ndarray
        Array of weights with shape (n_points,).
    """
    w = np.zeros(n_points)
    w[0] = 1.0
    
    # Recursive calculation of binomial coefficients
    for k in range(1, n_points):
        w[k] = w[k-1] * (1 - (alpha + 1) / k)
        
    return w

def get_l1_weights(alpha: float, n_points: int) -> np.ndarray:
    """
    Calculates weights for the L1 approximation scheme (Caputo derivative).

    Formula:
        b[k] = (k+1)^(1-alpha) - k^(1-alpha)

    Parameters
    ----------
    alpha : float
        The fractional order.
    n_points : int
        Number of points (typically len(dy)).

    Returns
    -------
    np.ndarray
        Array of L1 weights.
    """
    # Create an array k = [0, 1, 2, ..., n-1]
    k = np.arange(n_points)
    
    # Vectorized computation of L1 weights
    weights = ((k + 1) ** (1 - alpha)) - (k ** (1 - alpha))
    
    return weights

def step_function(t: np.ndarray, t_start: float, magnitude: float = 1.0) -> np.ndarray:
    """
    Generates a Heaviside step function.

    Parameters
    ----------
    t : np.ndarray
        Time array.
    t_start : float
        The time at which the step occurs.
    magnitude : float, optional
        The height of the step (default is 1.0).

    Returns
    -------
    np.ndarray
        Signal array where values are 0 before t_start and `magnitude` after.
    """
    y = np.zeros_like(t)
    # Set values to magnitude where time >= t_start
    y[t >= t_start] = magnitude
    return y