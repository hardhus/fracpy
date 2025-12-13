import unittest
import numpy as np
from fracpy.numeric.grunwald_letnikov import GLDerivative
from fracpy.numeric.caputo import CaputoDerivative

class TestBackendConsistency(unittest.TestCase):
    """
    Checks if C++ (cpp) and Python (python) backends produce 
    identical results (within reasonable floating point tolerance).
    """

    def setUp(self):
        self.n_points = 1000
        self.dt = 0.01
        self.t = np.arange(0, self.n_points * self.dt, self.dt)
        # Random data to avoid special case symmetries
        np.random.seed(42)
        self.y = np.sin(self.t) + 0.1 * np.random.randn(len(self.t))
        
    def test_gl_consistency(self):
        """Grünwald-Letnikov: CPP vs Python consistency check."""
        alpha = 0.6
        
        # 1. Pure Python Computation
        gl_py = GLDerivative(alpha=alpha, backend='python')
        res_py = gl_py(self.y, self.dt)
        
        # 2. C++ Computation
        try:
            gl_cpp = GLDerivative(alpha=alpha, backend='cpp')
            res_cpp = gl_cpp(self.y, self.dt)
        except RuntimeError:
            self.skipTest("C++ Backend not available")

        # 3. Compare
        # Difference should be extremely small (mostly due to associativity order)
        np.testing.assert_allclose(res_cpp, res_py, rtol=1e-10, atol=1e-12, 
                                   err_msg="GL Derivative: C++ and Python results differ!")

    def test_caputo_consistency(self):
        """Caputo: CPP vs Python consistency check."""
        alpha = 0.4
        
        # 1. Pure Python Computation
        cap_py = CaputoDerivative(alpha=alpha, backend='python')
        res_py = cap_py(self.y, self.dt)
        
        # 2. C++ Computation
        try:
            cap_cpp = CaputoDerivative(alpha=alpha, backend='cpp')
            res_cpp = cap_cpp(self.y, self.dt)
        except RuntimeError:
            self.skipTest("C++ Backend not available")

        # 3. Compare
        np.testing.assert_allclose(res_cpp, res_py, rtol=1e-10, atol=1e-12,
                                   err_msg="Caputo Derivative: C++ and Python results differ!")

if __name__ == '__main__':
    unittest.main()