import unittest
import numpy as np
from fracpy.numeric.grunwald_letnikov import GLDerivative

class TestConvergence(unittest.TestCase):
    """
    Tests the numerical convergence order of the methods.
    
    Theory:
    GL method has First Order Accuracy: O(dt).
    This means if we halve dt (dt -> dt/2), the error should approximately halve.
    Rate = Error(dt) / Error(dt/2) ≈ 2
    """
    
    def test_gl_convergence_order(self):
        alpha = 0.5
        # Test function: y = t^2 -> D^0.5 y = Gamma(3)/Gamma(2.5) * t^1.5
        
        t_target = 1.0
        exact_val = 1.50450555612735 # 2 / Gamma(2.5)
        
        dts = [0.1, 0.05, 0.025] # Halving the step size
        errors = []
        
        for dt in dts:
            t = np.arange(0, t_target + dt/100, dt)
            y = t**2
            
            model = GLDerivative(alpha=alpha)
            dy = model(y, dt)
            
            # Get value at t=1.0
            idx = int(t_target / dt)
            val = dy[idx]
            
            error = abs(val - exact_val)
            errors.append(error)
            
        # Check convergence rates
        # Rate 1: Error(0.1) / Error(0.05) should be around 2
        rate1 = errors[0] / errors[1]
        
        # Rate 2: Error(0.05) / Error(0.025) should be around 2
        rate2 = errors[1] / errors[2]
        
        # Allow some flexibility (numerical noise)
        # GL is strictly 1st order, so rates should be typically > 1.5
        self.assertGreater(rate1, 1.5, f"GL Convergence Rate 1 too low: {rate1}")
        self.assertGreater(rate2, 1.5, f"GL Convergence Rate 2 too low: {rate2}")

if __name__ == '__main__':
    unittest.main()