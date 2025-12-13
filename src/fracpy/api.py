"""
User-facing API functions (Facade pattern).

This module provides high-level functions for easy access to the library's
numerical and symbolic capabilities without importing specific classes.
"""

from .numeric.grunwald_letnikov import GLDerivative
from .numeric.caputo import CaputoDerivative
from .symbolic.wrappers import fractional_diff
from .core.exceptions import MethodError

def diff(y, dt, alpha, method='gl'):
    """
    Computes the numerical fractional derivative of a signal.

    This is a convenience wrapper around specific derivative classes 
    (GLDerivative, CaputoDerivative).

    Parameters
    ----------
    y : array_like
        Input signal data.
    dt : float
        Time step (sampling interval).
    alpha : float
        The order of the derivative (typically 0 < alpha < 2).
    method : str, optional
        The numerical method to use.
        - 'gl': Grünwald-Letnikov (default).
        - 'caputo': Caputo (L1 scheme).

    Returns
    -------
    np.ndarray
        The calculated fractional derivative.

    Raises
    ------
    MethodError
        If an invalid method name is provided.
    """
    if method == 'gl':
        model = GLDerivative(alpha=alpha)
        return model(y, dt)
    elif method == 'caputo':
        model = CaputoDerivative(alpha=alpha)
        return model(y, dt)
    else:
        # Hata mesajı İngilizceleştirildi
        raise MethodError(f"Unknown method: '{method}'. Valid options: 'gl', 'caputo'.")

def diff_symbolic(expr, var='t', alpha=0.5):
    """
    Computes the symbolic fractional derivative of an expression.

    Parameters
    ----------
    expr : str or sympy.Expr
        The mathematical expression (e.g., "t**2", "sin(t)").
    var : str, optional
        The variable to differentiate with respect to (default is 't').
    alpha : float, optional
        The order of the derivative (default is 0.5).

    Returns
    -------
    sympy.Expr
        The symbolic result.
    """
    return fractional_diff(expr, var, alpha)