import unittest
import numpy as np
import math
from fracpy.numeric.grunwald_letnikov import GLDerivative
from fracpy.numeric.caputo import CaputoDerivative

class TestNumeric(unittest.TestCase):
    """
    Basic numerical accuracy tests against simple analytical cases.
    """
    
    def setUp(self):
        # Runs before each test
        self.dt = 0.01
        self.t = np.arange(0, 2, self.dt)
        
    def test_gl_linear_function(self):
        """GL Derivative: Verify D^0.5 [t] matches analytical result."""
        y = self.t
        alpha = 0.5
        
        model = GLDerivative(alpha=alpha)
        dy = model(y, self.dt)
        
        # Analytical Expectation: D^0.5 (t) = t^0.5 / Gamma(1.5)
        expected = (self.t ** 0.5) / math.gamma(1.5)
        
        # GL error is higher at the very beginning (transient), check towards the end.
        idx = -10 
        self.assertAlmostEqual(dy[idx], expected[idx], places=1)

    def test_caputo_constant(self):
        """Caputo Derivative: Derivative of a constant must be 0."""
        y = np.full_like(self.t, 5.0) # y = [5, 5, 5...]
        alpha = 0.5
        
        model = CaputoDerivative(alpha=alpha)
        dy = model(y, self.dt)
        
        # Mean absolute value should be extremely close to 0
        mean_val = np.mean(np.abs(dy))
        self.assertAlmostEqual(mean_val, 0.0, places=5)

if __name__ == '__main__':
    unittest.main()