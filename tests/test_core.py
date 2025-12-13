import unittest
from fracpy.core.operator import FractionalOperator
from fracpy.core.exceptions import InvalidAlphaError

class TestCore(unittest.TestCase):
    """
    Unit tests for the Core module and Exceptions.
    """
    
    def test_negative_alpha_raises_error(self):
        """Ensure InvalidAlphaError is raised when alpha is negative."""
        
        # Create a dummy concrete class since FractionalOperator is abstract
        class DummyOperator(FractionalOperator):
            def compute(self, y, dt):
                return y

        # Attempt to initialize with negative alpha
        with self.assertRaises(InvalidAlphaError):
            _ = DummyOperator(alpha=-0.5)

    def test_valid_alpha(self):
        """Ensure valid alpha initialization works correctly."""
        class DummyOperator(FractionalOperator):
            def compute(self, y, dt):
                return y
        
        try:
            op = DummyOperator(alpha=0.5)
            self.assertEqual(op.alpha, 0.5)
        except InvalidAlphaError:
            self.fail("Valid alpha value (0.5) raised InvalidAlphaError unexpectedly!")

if __name__ == '__main__':
    unittest.main()