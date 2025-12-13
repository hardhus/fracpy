"""
Custom exception classes for the FracPy library.
"""

class FracPyError(Exception):
    """
    Base class for all exceptions in the FracPy library.
    
    Users can catch this exception to handle any error originating 
    from this library specifically.
    """
    pass

class InvalidAlphaError(FracPyError):
    """
    Raised when the fractional order (alpha) is invalid.
    For example, when alpha < 0.
    """
    def __init__(self, alpha, message=None):
        self.alpha = alpha
        if message is None:
            # Hata mesajını da İngilizce yaptık
            message = f"Invalid alpha value: {alpha}. Typically 0 < alpha < 2 is expected."
        super().__init__(message)

class DimensionError(FracPyError):
    """
    Raised when input dimensions are inconsistent.
    (e.g., time array and data array have different lengths).
    """
    pass

class MethodError(FracPyError):
    """
    Raised when an unknown or unsupported method is requested.
    """
    pass