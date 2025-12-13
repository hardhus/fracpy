import unittest
import numpy as np
from fracpy.solvers import solve_fde

class TestSolvers(unittest.TestCase):
    """
    Unit tests for Fractional Differential Equation (FDE) solvers.
    """
    
    def test_fde_shape_and_limit(self):
        """Test solver output dimensions and asymptotic behavior."""
        
        # System: D^0.8 y(t) = -y(t) (Fractional decay)
        def model(t, y):
            return -y
            
        t = np.linspace(0, 5, 50)
        y0 = 1.0
        alpha = 0.8
        
        y_sol = solve_fde(model, t, y0, alpha)
        
        # 1. Dimension Test
        self.assertEqual(len(y_sol), 50)
        
        # 2. Logic Test: Should decay, so final value < initial value
        self.assertLess(y_sol[-1], 1.0)
        
        # 3. Logic Test: Theoretical solution is Mittag-Leffler, which stays positive here
        self.assertGreater(y_sol[-1], 0.0)

if __name__ == '__main__':
    unittest.main()