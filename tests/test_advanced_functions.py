import unittest
import numpy as np
from fracpy.numeric.grunwald_letnikov import GLDerivative
from fracpy.numeric.caputo import CaputoDerivative

class TestAdvancedFunctions(unittest.TestCase):
    
    def setUp(self):
        self.dt = 0.01
        self.t_max = 20.0 # Long duration to see asymptotic behavior
        self.t = np.arange(0, self.t_max, self.dt)
        
    def test_sine_wave_asymptotic(self):
        """
        Test D^alpha [sin(t)] = sin(t + alpha*pi/2) for large t.
        Note: This is an asymptotic property valid when transient terms die out.
        """
        alpha = 0.5
        y = np.sin(self.t)
        
        model = GLDerivative(alpha=alpha)
        dy = model(y, self.dt)
        
        # Analytical Asymptotic Solution: Phase shift of alpha * pi / 2
        expected_phase_shift = alpha * np.pi / 2
        expected_y = np.sin(self.t + expected_phase_shift)
        
        # Compare only the last part of the signal (steady state)
        # to avoid initial value effects.
        start_idx = int(10.0 / self.dt) # Start checking after t=10
        
        diff = np.abs(dy[start_idx:] - expected_y[start_idx:])
        mae = np.mean(diff)
        
        self.assertLess(mae, 0.05, f"Sine wave fractional derivative error too high: {mae}")

    def test_polynomial_verification(self):
        """
        Test D^alpha [t^3] against symbolic ground truth.
        """
        alpha = 0.5
        k = 3
        
        # Numeric Calculation
        y = self.t ** k
        model = CaputoDerivative(alpha=alpha)
        dy = model(y, self.dt)
        
        # Check at t=1.0
        target_t = 1.0
        idx = int(target_t / self.dt)
        num_val = dy[idx]
        
        # Symbolic Calculation
        from fracpy.api import diff_symbolic
        import sympy as sp
        
        t_sym = sp.symbols('t')
        expr = t_sym ** k
        deriv_expr = diff_symbolic(expr, 't', alpha)
        exact_val = float(deriv_expr.subs(t_sym, target_t).evalf())
        
        # Comparison
        self.assertAlmostEqual(num_val, exact_val, places=2, 
                               msg=f"Numeric polynomial derivative {num_val} does not match symbolic {exact_val}")

if __name__ == '__main__':
    unittest.main()