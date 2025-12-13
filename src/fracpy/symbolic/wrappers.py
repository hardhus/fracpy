"""
SymPy wrappers for symbolic fractional differentiation.

This module provides classes and functions to compute exact symbolic 
fractional derivatives using standard formulas (e.g., Power Rule).
"""

import sympy as sp

class SymbolicDifferentiator:
    """
    SymPy-based symbolic fractional differentiator.

    This class implements rules for computing fractional derivatives of standard
    mathematical functions (polynomials, exponentials).

    Note
    ----
    This implementation primarily follows the Caputo definition for constants 
    (derivative of a constant is 0) and the Power Rule for polynomials.
    """
    
    def __init__(self, alpha):
        """
        Initialize the differentiator.

        Parameters
        ----------
        alpha : float
            The order of the fractional derivative.
        """
        self.alpha = alpha

    def diff(self, expr, var):
        """
        Computes the fractional derivative of an expression.

        Parameters
        ----------
        expr : sympy.Expr
            The mathematical expression (e.g., x**2 + x).
        var : sympy.Symbol
            The variable to differentiate with respect to (e.g., t).

        Returns
        -------
        sympy.Expr
            The resulting symbolic expression.
        """
        # Expand the expression to handle polynomials like (t+1)**2 -> t**2 + 2t + 1
        expr = sp.expand(expr)
        
        # Apply Linearity Rule: D(f + g) = D(f) + D(g)
        if expr.func == sp.Add:
            return sum(self._diff_term(term, var) for term in expr.args)
        else:
            return self._diff_term(expr, var)

    def _diff_term(self, term, var):
        """
        Internal helper to differentiate a single term.
        """
        
        # Separate coefficient and kernel (e.g., 5*x^2 -> coeff=5, kernel=x^2)
        coeff, kernel = term.as_coeff_Mul()
        
        # CASE 0: Constants
        # If the term does not contain the variable, it is a constant.
        # Under Caputo definition, D^a (C) = 0.
        if not kernel.has(var):
            return 0
            
        # CASE 1: Polynomials (Power Rule)
        # D^a (t^k) = Gamma(k+1) / Gamma(k+1-a) * t^(k-a)
        if kernel.is_Pow and kernel.base == var:
            k = kernel.exp
            gamma_part = sp.gamma(k + 1) / sp.gamma(k + 1 - self.alpha)
            return coeff * gamma_part * (var ** (k - self.alpha))
            
        # CASE 2: Linear term (t)
        # Treated as t^1
        elif kernel == var:
            k = 1
            gamma_part = sp.gamma(k + 1) / sp.gamma(k + 1 - self.alpha)
            return coeff * gamma_part * (var ** (1 - self.alpha))
        
        # CASE 3: Exponential Function (e^(lambda * t))
        # D^a (e^lt) = l^a * e^lt
        elif kernel.func == sp.exp:
            # Get the argument inside exp (e.g., lambda * t)
            arg = kernel.args[0]
            if arg.has(var):
                # Find the rate lambda by differentiating the argument
                lam = arg.diff(var)
                # Apply formula only if lambda is constant
                if not lam.has(var):
                    return coeff * (lam ** self.alpha) * kernel

        # FALLBACK: Unknown functions
        # Return an unevaluated Derivative object
        return sp.Derivative(term, var, self.alpha)

# User-facing helper function
def fractional_diff(expr_str, var_str='t', alpha=0.5):
    """
    Computes the symbolic fractional derivative from a string input.

    Parameters
    ----------
    expr_str : str
        Mathematical expression as a string (e.g., "t**2").
    var_str : str, optional
        Variable name (default is 't').
    alpha : float, optional
        Order of derivative (default is 0.5).

    Returns
    -------
    sympy.Expr
        The symbolic result.
    """
    t = sp.symbols(var_str)
    expr = sp.sympify(expr_str)
    
    # Corrected class name usage
    solver = SymbolicDifferentiator(alpha)
    result = solver.diff(expr, t)
    
    return result