import unittest
import sympy as sp
from fracpy.api import diff_symbolic

class TestSymbolic(unittest.TestCase):
    """
    Tests for the symbolic wrapper around SymPy.
    """
    
    def test_polynomial(self):
        """Verify symbolic fractional derivative of t^2."""
        # D^0.5 (t^2)
        res = diff_symbolic("t**2", alpha=0.5)
        
        # Evaluation at t=1.0
        # Expected: t^1.5 * (Gamma(3)/Gamma(2.5)) ≈ 1.5045
        val = float(res.subs('t', 1.0).evalf())
        self.assertAlmostEqual(val, 1.5045, places=3)
        
    def test_exponential(self):
        """Verify symbolic fractional derivative of exp(2*t)."""
        # D^0.5 (e^(2t)) = sqrt(2) * e^(2t)
        res = diff_symbolic("exp(2*t)", alpha=0.5)
        
        # Evaluation at t=0
        # Expected: sqrt(2) * 1 ≈ 1.414
        val_at_0 = res.subs('t', 0).evalf()
        self.assertAlmostEqual(float(val_at_0), 1.4142, places=3)

if __name__ == '__main__':
    unittest.main()